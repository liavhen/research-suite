"""Slack: a short executive summary on MILESTONES only, never per job and never on a timer.

Milestones: a batch is submitted, a whole tag completes, a job fails for good, an allocation is lost / starts /
is released, a daemon error. Individual job starts and finishes, inspection flags and acquisition retries are NOT
milestones; they show up in the next message. The first milestone opens a `window_min` (default 15) window, so
milestones that come together arrive as ONE message.

Message = headline (GPUs held / busy / idle), milestones since the last message, one progress line per active tag
(done/total, pace, ETA), holdings (each allocation and what its GPUs run, idle flagged), bottom line.
Config (optional): config.json "slack": {"window_min": 15}.
"""
import collections
import json
import re
import statistics
import time

from dispatch.core import ACTIVE, HOME, SLACK_QUEUE, config, notify

STATE = HOME / "slack_state.json"
LISTED = ("submit", "start", "done", "failed", "alloc", "acquire", "release", "anomaly", "daemon-error", "stall")
MILESTONE = ("submit", "failed", "alloc", "daemon-error")   # + "done" that completes a tag; releases are listed, not milestones


def _state():
    try:
        st = json.loads(STATE.read_text())
    except (OSError, ValueError):
        st = {}
    st.setdefault("cursor", time.time())     # events up to here are already reported
    st.setdefault("window_start", None)      # ts of the first unreported trigger event
    return st


def _window_min():
    return float((config().get("slack") or {}).get("window_min", 15))


def _hm(t):
    return time.strftime("%H:%M", time.localtime(t))


def _dur(s):
    s = max(int(s), 0)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60} min"


CAUSE_TEXT = [  # (regex on the failure text, plain-English cause)
    (r"EADDRINUSE|address already in use", "port clash between jobs on one node"),
    (r"out of memory|OutOfMemory|\boom\b", "out of GPU memory"),
    (r"CANCELLED|step vanished|Force Terminated|preempt", "stopped or preempted"),
    (r"Stale file handle|Input/output|NCCL|No CUDA GPUs|EOFError", "transient cluster/IO error"),
    (r"Killed|oom-kill", "killed by the host (RAM?)"),
]


def plain_cause(msg):
    for rx, text in CAUSE_TEXT:
        if re.search(rx, msg, re.I):
            return text
    m = re.search(r"(\w+(?:Error|Exception)[^\n]{0,60})", msg)
    return f"code error: {m.group(1)}" if m else "exited unexpectedly"


def _tag(j):
    return (j["tag"] or j["name"].split(":")[0]) if j else "?"


def _tag_progress(jobs, tag, now):
    """(done, total, run time so far, median job duration, pace jobs/h, ETA) for one tag."""
    js = [j for j in jobs if _tag(j) == tag and j["status"] != "cancelled"]
    done = [j for j in js if j["status"] == "done"]
    left = [j for j in js if j["status"] in ACTIVE + ("queued", "held", "blocked")]
    starts = [j["started"] for j in js if j["started"]]
    first = min(starts) if starts else None
    durs = [j["ended"] - j["started"] for j in done if j["ended"] and j["started"]]
    recent = [j for j in done if j["ended"] and j["ended"] > now - 3600]
    span = min(3600, now - first) if first else 0
    pace = len(recent) / (span / 3600) if span > 300 and recent else None
    eta = now + len(left) / pace * 3600 if pace and left else None
    end = max((j["ended"] for j in done if j["ended"]), default=now) if not left else now
    return dict(done=len(done), total=len(js), left=len(left), run=(end - first) if first else 0,
                med=statistics.median(durs) if durs else None, pace=pace, eta=eta)


def _holdings(con, now):
    """[(line, idle)] per allocation: type, node, and what each of its GPUs runs."""
    running = con.execute(f"SELECT * FROM jobs WHERE status IN {ACTIVE}").fetchall()
    rows, gpus, idle = [], 0, 0
    for a in con.execute("SELECT * FROM allocs ORDER BY name").fetchall():
        if a["state"] != "RUNNING":
            rows.append(f"• {a['name']} ({a['gpu_type']}): requested, {a['state'] or 'pending'}")
            continue
        probe = json.loads(a["probe"] or "[]") or [{"index": 0}]
        parts = []
        for g in probe:
            gpus += 1
            here = [j for j in running if j["alloc"] == a["name"] and (j["gpu"] or 0) == g.get("index", 0)]
            if here:
                c = collections.Counter(_tag(j) for j in here)
                parts.append(" + ".join(f"{t}×{n}" if n > 1 else t for t, n in c.most_common()))
            else:
                idle += 1
                since = f" {_dur(now - a['idle_since'])}" if a["idle_since"] else ""
                parts.append(f"⚠️ idle{since}" + (" (draining)" if not a["enabled"] else ""))
        label = f"{a['gpu_type']}×{len(probe)}" if len(probe) > 1 else a["gpu_type"]
        rows.append(f"• {a['name']} ({label}, {a['node'] or '?'}): " + " | ".join(parts))
    return rows, gpus, idle


def _milestones(con, events, jobs):
    """Events that justify a message: MILESTONE kinds, plus a 'done' that leaves its tag with nothing left."""
    by_id = {j["id"]: j for j in jobs}
    open_tags = {_tag(j) for j in jobs if j["status"] in ACTIVE + ("queued", "held", "blocked")}
    out = []
    for e in events:
        if e["kind"] in MILESTONE:
            out.append(e)
        elif e["kind"] == "done" and _tag(by_id.get(e["job"])) not in open_tags:
            out.append(e)
    return out


def _text(con, events, since):
    now = time.time()
    jobs = con.execute("SELECT * FROM jobs").fetchall()
    by_id = {j["id"]: j for j in jobs}
    hold, gpus, idle = _holdings(con, now)
    waiting = sum(1 for j in jobs if j["status"] == "queued" and j["kind"] == "gpu")
    lines = [f"*GPUs: {gpus} held · {gpus - idle} busy · {idle} idle*" + (" ⚠️" if idle else "") +
             f"  ({sum(1 for j in jobs if j['status'] in ACTIVE)} jobs running, {waiting} waiting)"]
    news = []
    submitted = collections.Counter(_tag(by_id.get(e["job"])) for e in events if e["kind"] == "submit")
    news += [f"• 📥 *{t}*: {n} jobs submitted" for t, n in submitted.items()]
    finished = {_tag(by_id.get(e["job"])) for e in _milestones(con, events, jobs) if e["kind"] == "done"}
    for t in finished:
        p = _tag_progress(jobs, t, now)
        news.append(f"• ✅ *{t}* complete: {p['done']} jobs in {_dur(p['run'])}"
                    + (f" (~{_dur(p['med'])}/job)" if p["med"] else ""))
    fails = collections.Counter((_tag(by_id.get(e["job"])), plain_cause(e["msg"]))
                                for e in events if e["kind"] == "failed")
    news += [f"• ❌ *{t}*: {n} failed — {c}" for (t, c), n in fails.most_common(4)]
    cap = [re.sub(r"\s*\(job \d+\)|for \d+ waiting job\(s\), max \d+ GiB|; its jobs are requeued.*", "", e["msg"])[:80]
           for e in events if e["kind"] in ("alloc", "release")]
    if cap:
        news.append("• 🖥 " + "; ".join(cap[:3]) + (f" (+{len(cap) - 3} more)" if len(cap) > 3 else ""))
    news += [f"• ⚠️ daemon error: {e['msg'][:90]}" for e in events if e["kind"] == "daemon-error"][:1]
    lines += [f"_Since {_hm(since)}:_"] + news
    active = sorted({_tag(j) for j in jobs if j["status"] in ACTIVE + ("queued", "held", "blocked")})
    if active:
        lines.append("_In progress:_")
        etas = []
        for t in active:
            p = _tag_progress(jobs, t, now)
            etas.append(p["eta"])
            lines.append(f"• {t}: {p['done']}/{p['total']}"
                         + (f", ETA {_hm(p['eta'])}" if p["eta"] else ", ETA after first results"))
    lines.append("_Holdings:_")
    lines += hold
    if idle and waiting:
        bottom = f"{idle} GPU(s) idle while {waiting} jobs wait — nothing that waits fits them"
    elif idle:
        bottom = f"{idle} GPU(s) idle, nothing waiting — release candidates"
    else:
        bottom = "all GPUs busy" + (f", {waiting} jobs queued" if waiting else ", nothing waiting")
    if fails:
        bottom += f"; {sum(fails.values())} failure(s) need a look"
    known = [e for e in (etas if active else []) if e]
    if known:
        bottom += f"; all current work done ≈{_hm(max(known))}"
    lines.append(f"*Bottom line:* {bottom}.")
    return "\n".join(lines)


def maybe_send(con):
    st = _state()
    now = time.time()
    if st["window_start"] is None:
        events = con.execute(f"SELECT * FROM events WHERE ts > ? AND kind IN {LISTED} ORDER BY ts",
                             (st["cursor"],)).fetchall()
        ms = _milestones(con, events, con.execute("SELECT * FROM jobs").fetchall())
        if ms:
            st["window_start"] = ms[0]["ts"]
    if st["window_start"] and now - st["window_start"] >= _window_min() * 60:
        events = con.execute(f"SELECT * FROM events WHERE ts > ? AND ts <= ? AND kind IN {LISTED} ORDER BY ts",
                             (st["cursor"], now)).fetchall()
        notify(_text(con, events, st["cursor"]))
        st["cursor"], st["window_start"] = now, None
        SLACK_QUEUE.write_text("")            # legacy per-event queue: everything is covered by the summary
    STATE.write_text(json.dumps(st))
