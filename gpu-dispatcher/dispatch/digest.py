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
URGENT = {"daemon-error", "alloc", "failed"}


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
            (k, [i for i in items if i["kind"] == k]) for k in ("daemon-error", "alloc", "failed")).items():
        if not group:
            continue
        if kind == "failed":
            by = collections.Counter(_cause(i["msg"]) for i in group)
            names = ", ".join(sorted({i["msg"].split(":")[0] for i in group})[:4])
            lines.append(f"• {len(group)} job(s) failed for good ({names}{', …' if len(group) > 4 else ''})")
            lines += [f"   – {n}× {c}" for c, n in by.most_common(3)]
        elif kind == "alloc":
            lines += [f"• capacity: {i['msg']}" for i in group[:4]]
        else:
            lines += [f"• daemon error: {i['msg'][:150]}" for i in group[:2]]
    lines.append("Bottom line: the dispatcher session is on it; details: `fwd events`.")
    return "\n".join(lines)


def _digest_text(con, since):
    now = time.time()
    counts = dict(con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    run = counts.get("running", 0) + counts.get("starting", 0)
    head = (f"*fwdispatch digest {_hm(since)}–{_hm(now)}*\n"
            f"Queue: {run} running · {counts.get('queued', 0)} queued · {counts.get('done', 0)} done"
            + (f" · {counts['failed']} failed" if counts.get("failed") else "")
            + (f" · {counts['blocked']} blocked" if counts.get("blocked") else ""))
    lines = [head]
    tags = con.execute("SELECT tag, status, COUNT(*) n FROM jobs WHERE tag IS NOT NULL GROUP BY tag, status").fetchall()
    by_tag = collections.defaultdict(dict)
    for r in tags:
        by_tag[r["tag"]][r["status"]] = r["n"]
    open_tags = [t for t, c in by_tag.items() if any(c.get(s) for s in ("queued", "running", "starting", "blocked"))]
    if open_tags:
        lines.append("Progress:")
        for t in sorted(open_tags):
            c = by_tag[t]
            total = sum(c.values())
            eta = con.execute(f"SELECT MAX(started + est_min * 60) FROM jobs WHERE tag=? AND status IN {ACTIVE} "
                              "AND est_min IS NOT NULL", (t,)).fetchone()[0]
            lines.append(f"• {t}: {c.get('done', 0)}/{total} done, {c.get('running', 0)} running"
                         + (f", longest running job ends ≈{_hm(eta)}" if eta and eta > now else ""))
    ev = con.execute("SELECT * FROM events WHERE ts > ? ORDER BY ts", (since,)).fetchall()
    k = collections.defaultdict(list)
    for e in ev:
        k[e["kind"]].append(e)
    changes = []
    if k["done"]:
        named = [e["msg"].split(" (")[0] for e in k["done"] if ":" not in e["msg"].split(" (")[0]]
        changes.append(f"✓ {len(k['done'])} finished" + (f" incl. {', '.join(named[:4])}" if named else ""))
    for kind, label in (("failed", "✗ failed for good"), ("retry", "↻ retried"), ("preempted", "⤺ preempted, requeued")):
        if k[kind]:
            by = collections.Counter(_cause(e["msg"]) for e in k[kind]).most_common(2)
            changes.append(f"{label}: {len(k[kind])} ({'; '.join(f'{n}× {c}' for c, n in by)})")
    if k["blocked-summary"]:
        changes.append(f"⚠ blocked: {sum(int(e['msg'].split()[0]) for e in k['blocked-summary'])} job(s) behind "
                       f"failed dependencies")
    for kind, label in (("acquire", "⤴"), ("release", "⤵"), ("alloc", "⚡"), ("stall", "⏸")):
        changes += [f"{label} {e['msg'][:110]}" for e in k[kind][:3]]
    if changes:
        lines.append("Since last digest:")
        lines += [f"• {c}" for c in changes]
    bad = bool(k["failed"] or k["blocked-summary"] or k["stall"] or k["daemon-error"])
    lines.append("Bottom line: " + ("needs a look (see above)." if bad else
                                    "all running as planned." if run else "idle."))
    return "\n".join(lines), bool(ev) or run > 0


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
