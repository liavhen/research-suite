"""Slack, rate-limited and consolidated: no message per event.

- Urgent batch (daemon errors, lost allocations, jobs that failed for good): all urgent events of the last minutes in
  ONE message, at most every `urgent_min` (default 10).
- Digest every `digest_min` (default 60), only if something happened: the queue at a glance, per-tag progress with
  an ETA, and what changed since the last digest, grouped (done / failures by cause / retries / capacity).
Config (optional): config.json "slack": {"digest_min": 60, "urgent_min": 10}.
"""
import collections
import json
import re
import time

from dispatch.core import ACTIVE, HOME, SLACK_QUEUE, config, notify

STATE = HOME / "slack_state.json"
URGENT = {"daemon-error", "alloc", "failed", "anomaly"}


def _state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"last_digest": time.time(), "last_urgent": 0}


def _cfg():
    c = config().get("slack") or {}
    return float(c.get("digest_min", 60)), float(c.get("urgent_min", 10))


def _hm(t):
    return time.strftime("%H:%M", time.localtime(t))


def _cause(msg):
    """'name: class: detail' -> 'class: short detail' (groups identical failures)."""
    m = re.search(r":\s*(oom|preempted|transient|killed|code|unknown):\s*(.*)", msg)
    if not m:
        return msg[:80]
    detail = re.sub(r"(srun: error: )[^:\s]+:", r"\1<node>:", m.group(2))     # group across nodes
    detail = re.sub(r"#?\d{3,}", "N", detail)
    return f"{m.group(1)}: {detail[:70]}"


def _urgent_text(items):
    lines = ["*fwdispatch: needs attention*"]
    for kind, group in collections.OrderedDict(
            (k, [i for i in items if i["kind"] == k]) for k in ("daemon-error", "anomaly", "alloc", "failed")).items():
        if not group:
            continue
        if kind == "failed":
            by = collections.Counter(_cause(i["msg"]) for i in group)
            names = ", ".join(sorted({i["msg"].split(":")[0] for i in group})[:4])
            lines.append(f"• {len(group)} job(s) failed for good ({names}{', …' if len(group) > 4 else ''})")
            lines += [f"   – {n}× {c}" for c, n in by.most_common(3)]
        elif kind == "anomaly":
            lines += [f"• GPU check: {i['msg'][:140]}" for i in group[:6]]
        elif kind == "alloc":
            lines += [f"• capacity: {i['msg']}" for i in group[:4]]
        else:
            lines += [f"• daemon error: {i['msg'][:150]}" for i in group[:2]]
    lines.append("Bottom line: the dispatcher session is on it; details: `fwd events`.")
    return "\n".join(lines)


CAUSE_TEXT = [  # (regex on the failure/event text, plain-English cause)
    (r"EADDRINUSE|address already in use", "port clash between jobs on one node"),
    (r"out of memory|OutOfMemory|\boom\b", "out of GPU memory"),
    (r"CANCELLED|step vanished|Force Terminated|preempt", "stopped or preempted, restarted"),
    (r"Stale file handle|Input/output|NCCL|No CUDA GPUs|EOFError", "transient cluster/IO error"),
    (r"Killed|oom-kill", "killed by the host (RAM?)"),
]


def plain_cause(msg):
    for rx, text in CAUSE_TEXT:
        if re.search(rx, msg, re.I):
            return text
    m = re.search(r":\s*code:\s*(\w+(?:Error|Exception)[^\n]{0,60})", msg)
    return f"code error: {m.group(1)}" if m else "exited unexpectedly"


def _target_steps(cmd):
    m = re.search(r"--(?:steps|max[-_]steps|iters|max[-_]iter|total[-_]steps)[= ](\d+)", cmd or "")
    return int(m.group(1)) if m else None


def _digest_text(con, since):
    """Current state first (from the queue + the last on-node inspection), then what changed, in plain English."""
    now = time.time()
    try:
        ins = json.loads((HOME / "inspect_state.json").read_text())
    except (OSError, ValueError):
        ins = {"ts": 0, "jobs": {}}
    jobs = con.execute("SELECT * FROM jobs").fetchall()
    running = [j for j in jobs if j["status"] in ACTIVE]
    long_jobs = [j for j in running if j["grp"] or (j["est_min"] or 0) >= 60]
    failed_now = [j for j in jobs if j["status"] == "failed" and (j["ended"] or 0) > since]
    blocked_now = sum(1 for j in jobs if j["status"] == "blocked")
    anomalies = con.execute("SELECT COUNT(*) FROM events WHERE kind='anomaly' AND ts > ?", (since,)).fetchone()[0]
    gpus = sum(len(json.loads(a["probe"] or "[]")) for a in con.execute(
        "SELECT probe FROM allocs WHERE enabled=1 AND state='RUNNING'"))
    autos = con.execute("SELECT gpu_type FROM allocs WHERE auto=1 AND state='RUNNING'").fetchall()
    healthy = not failed_now and not blocked_now and not anomalies
    lines = [f"*fwdispatch · {_hm(since)}–{_hm(now)}*"]
    check = f"last GPU check {_hm(ins['ts'])}" if ins.get("ts") else "no GPU check yet"
    lines.append(("✅ All healthy" if healthy else "⚠️ Needs attention") +
                 f" — {len(long_jobs)} training(s) running on {gpus} GPUs"
                 + (f" ({len(autos)} auto-acquired: {', '.join(a['gpu_type'] for a in autos)})" if autos else "")
                 + f"; {check}, {anomalies} anomal{'y' if anomalies == 1 else 'ies'} this window.")
    if long_jobs:
        lines.append("Trainings:")
        rows = []
        for j in long_jobs:
            st = ins.get("jobs", {}).get(str(j["id"]), {})
            step, its, tgt = st.get("step"), st.get("its"), _target_steps(j["cmd"])
            eta = now + (tgt - step) / its if (step is not None and its and tgt) else None
            rows.append((eta or 9e18, f"• {j['name']}: " + (f"{step:,}/{tgt:,}" if step is not None and tgt else
                         f"step {step}" if step is not None else "starting") +
                         (f" · {its:.2f} it/s" if its else "") + (f" · done ≈{_hm(eta)}" if eta else "") +
                         (f" · loss {st['loss']}" if st.get("loss") else "")))
        lines += [r for _, r in sorted(rows)]
    stage = collections.defaultdict(lambda: collections.Counter())
    for j in jobs:
        if ":" in (j["name"] or "") and j["tag"]:
            stage[(j["tag"], j["name"].rsplit(":", 1)[1])][j["status"]] += 1
    tags = sorted({t for t, _ in stage})
    for t in tags:
        parts = []
        for (tt, st_name), c in stage.items():
            if tt != t:
                continue
            total = sum(c.values())
            parts.append(f"{st_name} {c['done']}/{total}" + (f" ({c['running']} running)" if c["running"] else ""))
        lines.append(f"Evals ({t}): " + " · ".join(sorted(parts)))
    ev = con.execute("SELECT * FROM events WHERE ts > ? AND kind IN ('failed','retry','preempted','acquire',"
                     "'release','alloc','stall','anomaly') ORDER BY ts", (since,)).fetchall()
    status = {j["id"]: j["status"] for j in jobs}
    resolved, open_ = collections.Counter(), collections.Counter()
    other = []
    for e in ev:
        if e["kind"] in ("failed", "retry", "preempted"):
            (open_ if status.get(e["job"]) in ("failed", "blocked") else resolved)[plain_cause(e["msg"])] += 1
        elif e["kind"] in ("acquire", "release", "alloc"):
            other.append(re.sub(r"\s*\(job \d+\)|for \d+ waiting job\(s\), max \d+ GiB", "", e["msg"])[:100])
        else:
            other.append(f"{e['kind']}: {e['msg'][:100]}")
    if open_ or failed_now or blocked_now:
        lines.append("Open problems:")
        lines += [f"• {n}× {c}" for c, n in open_.most_common(4)]
        if blocked_now:
            lines.append(f"• {blocked_now} job(s) blocked behind failed dependencies")
    if resolved:
        lines.append("Resolved automatically: " + "; ".join(f"{n}× {c}" for c, n in resolved.most_common(3)) + ".")
    if other:
        lines.append("Capacity & checks: " + "; ".join(other[:4]) + ".")
    if long_jobs:
        last = max((now + (_target_steps(j["cmd"]) - ins["jobs"][str(j["id"])]["step"]) /
                    ins["jobs"][str(j["id"])]["its"]) for j in long_jobs
                   if ins.get("jobs", {}).get(str(j["id"]), {}).get("its") and _target_steps(j["cmd"])
                   and ins["jobs"][str(j["id"])].get("step") is not None) if any(
            ins.get("jobs", {}).get(str(j["id"]), {}).get("its") for j in long_jobs) else None
        bottom = ("on track" if healthy else "running, see open problems") + (
            f"; last training done ≈{_hm(last)}" if last else "")
    else:
        bottom = "idle" if not running else "evals running"
    lines.append(f"Bottom line: {bottom}.")
    return "\n".join(lines), bool(ev) or bool(running)


def maybe_send(con):
    digest_min, urgent_min = _cfg()
    st = _state()
    now = time.time()
    try:
        queued = [json.loads(x) for x in SLACK_QUEUE.read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        queued = []
    urgent = [q for q in queued if q["kind"] in URGENT]
    if urgent and now - st["last_urgent"] >= urgent_min * 60:
        notify(_urgent_text(urgent))
        st["last_urgent"] = now
        rest = [q for q in queued if q["kind"] not in URGENT]
        SLACK_QUEUE.write_text("".join(json.dumps(q) + "\n" for q in rest))
    if now - st["last_digest"] >= digest_min * 60:
        text, worth = _digest_text(con, st["last_digest"])
        if worth:
            notify(text)
        st["last_digest"] = now
        SLACK_QUEUE.write_text("")            # everything not urgent is covered by the digest
    STATE.write_text(json.dumps(st))
