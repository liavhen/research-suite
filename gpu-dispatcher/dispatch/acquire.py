"""Capacity acquisition: when capacity was lost (preemption / allocation gone) and ready jobs cannot be placed, ask
Slurm for a new 1-GPU allocation of the best free GPU type; release such auto-acquired allocations when idle.

Everything cluster-specific comes from $FWD_HOME/config.json (nothing here is cluster-specific):
  "acquire": {
    "enabled": true,
    "trigger": "backlog",               # "backlog" (default): ready jobs waited > backlog_min, or capacity was lost;
                                        # "preemption": only after capacity was lost; "always": whenever jobs wait
    "backlog_min": 10,
    "overflow": false, "overflow_min": 30, "overflow_jobs": 20,   # opt-in; see overflow_active()
    "window_h": 12,                     # how long after a loss the trigger stays armed
    "gpu_priority": [],                 # optional override, first = most wanted; default: dispatch/gpus.py RANK
    "gpu_mem_gib": {"A100": 80},        # optional per-type memory override (default: dispatch/gpus.py)
    "partitions": [{"name": "fast", "account": "lab"}, {"name": "public"}],   # tried in this order
    "cpus": 8, "mem": "64G", "time": "3-00:00:00",
    "max_auto_allocs": 4, "pending_timeout_min": 5, "idle_release_min": 30,
    "skip_types": ["mig"],              # types never requested: substring, or "=T" for exactly T ("=L4" keeps L40)
    "exclude_nodes": []                 # nodes never requested (e.g. GPU isolation/mapping broken there)
  }
Allocations are held by `sbatch --wrap 'sleep infinity'` with ONE GPU each (an overlap step then sees exactly that
GPU), job name fwd-auto, and registered as allocs with auto=1. Only auto=1 allocations are ever released.
"""
import json
import os
import re
import time

from dispatch.core import ACTIVE, config, event, file_ready, mark_loss, sh, slurm_jobs, type_ok
from dispatch.gpus import mem_gib, rank

ACQ = {"none_found": 0.0}   # last time an armed acquisition found nothing it may request
COOLDOWN = {}   # gpu type -> time until which we don't retry it (its request stayed pending)


def skip_match(s, t):
    """skip_types entry s matches gpu type t: "=T" exactly, otherwise as a substring (case-insensitive)."""
    return t.lower() == s[1:].lower() if s.startswith("=") else s.lower() in t.lower()


def _blocks():
    from dispatch.core import HOME
    try:
        return {k: v for k, v in json.loads((HOME / "partition_blocks.json").read_text()).items() if v > time.time()}
    except (OSError, ValueError):
        return {}


def _save_blocks(b):
    from dispatch.core import HOME
    (HOME / "partition_blocks.json").write_text(json.dumps(b))


def block_partition(part, seconds=3600):
    b = _blocks()
    b[part] = time.time() + seconds
    _save_blocks(b)


def unblock_partition(part):
    """One of our allocations in `part` ended: our per-user quota there has room again."""
    ACQ["last_try"] = 0.0                            # capacity changed: the next attempt need not wait
    b = _blocks()
    if b.pop(part, None) is not None:
        _save_blocks(b)


def cfg():
    c = config().get("acquire") or {}
    return dict(enabled=bool(c.get("enabled")), trigger=c.get("trigger", "preemption"), window_h=c.get("window_h", 12),
                prio=c.get("gpu_priority") or [], mem=c.get("gpu_mem_gib") or {},
                parts=c.get("partitions") or [], cpus=int(c.get("cpus", 8)), memory=c.get("mem", "64G"),
                tlimit=c.get("time", "3-00:00:00"), max_auto=int(c.get("max_auto_allocs", 4)),
                pend_min=float(c.get("pending_timeout_min", 5)), idle_min=float(c.get("idle_release_min", 30)),
                skip=c.get("skip_types", ["mig"]), exclude=c.get("exclude_nodes", []),
                backlog_min=float(c.get("backlog_min", 10)),
                overflow=bool(c.get("overflow", False)), overflow_min=float(c.get("overflow_min", 30)),
                overflow_jobs=int(c.get("overflow_jobs", 20)))


def free_gpus(partitions):
    """{(partition, type): free GPUs} on nodes that can take work, from sinfo Gres / GresUsed."""
    out = {}
    rc, txt, _ = sh("sinfo -h -N -O 'Partition:30,Gres:80,GresUsed:100,StateLong:20'")
    if rc:
        return out
    names = {p["name"] for p in partitions}
    for line in txt.splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        part, gres, used, state = f[0].rstrip("*"), f[1], f[2], f[3].lower()
        if part not in names or not re.match(r"(idle|mixed)", state):
            continue
        tot = {m[0]: int(m[1]) for m in re.findall(r"gpu:([^:,(]+):(\d+)", gres)}
        use = {m[0]: int(m[1]) for m in re.findall(r"gpu:([^:,(]+):(\d+)", used)}
        for t, n in tot.items():
            if n - use.get(t, 0) > 0:
                out[(part, t)] = out.get((part, t), 0) + n - use.get(t, 0)
    return out


def ready_since(j, ended):
    """When the job became runnable: created, its last dependency's end, its after_file settling (mtime + 60 s)."""
    t = j["created"] or 0
    deps = json.loads(j["deps"] or "[]")
    if deps:
        t = max([t] + [ended.get(d) or 0 for d in deps])
    if j["wait_file"]:
        try:
            t = max(t, os.stat(j["wait_file"]).st_mtime + 60)
        except OSError:
            pass
    return t


def ready_unplaced(con):
    """Ready (deps done, after_file settled) queued GPU jobs still waiting after the scheduler ran.
    -> (max gpu_mem, count, jobs), each job as a dict with an extra key "waited" (seconds since it became ready)."""
    rows = con.execute("SELECT id, status, ended FROM jobs").fetchall()
    st = {r["id"]: r["status"] for r in rows}
    ended = {r["id"]: r["ended"] for r in rows}
    now = time.time()
    need = []
    for j in con.execute("SELECT * FROM jobs WHERE status='queued' AND kind='gpu'"):
        if all(st.get(d) == "done" for d in json.loads(j["deps"] or "[]")) and \
                (not j["wait_file"] or file_ready(j["wait_file"])):     # a job waiting on a file is not demand
            d = dict(j)
            d["waited"] = now - ready_since(j, ended)
            need.append(d)
    return (max((j["gpu_mem"] for j in need), default=0), len(need), need)


def overflow_active(con):
    """Last resort: let ONE guest job run beside an exclusive job. Only when the backlog of ready non-exclusive jobs
    is large (>= overflow_jobs waiting > overflow_min) AND more capacity cannot be had (acquisition disabled, at its
    cap, or the last armed attempt found nothing requestable within the last 15 min)."""
    c = cfg()
    if not c["overflow"]:
        return False                  # default OFF: measured 30-55% training slowdown when a quota keeps it on
    _, _, waiting = ready_unplaced(con)
    old = [j for j in waiting if not j["exclusive"] and j["waited"] > c["overflow_min"] * 60]
    if len(old) < c["overflow_jobs"]:
        return False
    autos = con.execute("SELECT COUNT(*) FROM allocs WHERE auto=1").fetchone()[0]
    pending = con.execute("SELECT COUNT(*) FROM allocs WHERE auto=1 AND (state IS NULL OR state='PENDING')"
                          ).fetchone()[0]
    if pending:
        return False                                  # capacity is on its way: don't co-locate yet
    return not c["enabled"] or autos >= c["max_auto"] or time.time() - ACQ["none_found"] < 15 * 60


def maybe_acquire(con, last_loss, force_type=None):
    c = cfg()
    if not c["enabled"] or not c["parts"]:
        return
    autos = con.execute("SELECT * FROM allocs WHERE auto=1").fetchall()
    pending = [a for a in autos if a["state"] in ("PENDING", None, "")]
    for a in pending:                                   # give up on requests that do not start
        if a["ran"]:                                    # it RAN, then Slurm preempted + requeued it: capacity lost
            sh(f"scancel {a['jobid']}")
            unblock_partition(a["partition"] or "?")
            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
            mark_loss()
            event(con, "acquire", f"{a['name']} was preempted by Slurm (requeued as pending): released; its jobs "
                  f"are requeued from their checkpoints", slack=True)
            pending = []
            continue
        why = ((slurm_jobs() or {}).get(str(a["jobid"])) or {}).get("reason", "").strip()
        if re.search(r"QOSMax|QOSGrp|AssocMax|AssocGrp|MaxGRESPerUser|MaxTRESPerUser|MaxCpuPerUser", why):
            sh(f"scancel {a['jobid']}")               # a per-user/account LIMIT: waiting will not help
            block_partition(a["partition"] or "?")
            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
            event(con, "acquire", f"{a['gpu_type']} request cancelled: {why} (a per-user limit on that partition); "
                  f"not requesting there for 60 min", slack=True)
            pending = []
            continue
        if time.time() - (a["created"] or 0) > c["pend_min"] * 60:
            sh(f"scancel {a['jobid']}")
            COOLDOWN[a["gpu_type"]] = time.time() + 30 * 60
            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
            event(con, "acquire", f"{a['gpu_type']} request {a['jobid']} still pending after {c['pend_min']:.0f} min:"
                  f" cancelled, trying the next type")
            pending = []
    if pending or len(autos) >= c["max_auto"]:
        return
    mem_need, n, waiting = ready_unplaced(con)
    lost = last_loss and time.time() - last_loss < c["window_h"] * 3600
    backlog = any(j["waited"] > c["backlog_min"] * 60 for j in waiting)
    armed = force_type or c["trigger"] == "always" or lost or (c["trigger"] == "backlog" and backlog)
    if not armed or (n == 0 and not force_type):
        return
    if not force_type and time.time() - ACQ.get("last_try", 0) < 120:   # sinfo/sbatch at most every 2 min
        return
    ACQ["last_try"] = time.time()
    free = free_gpus(c["parts"])
    order = sorted({t for (_, t) in free}, key=lambda t: rank(t, c["prio"]))
    if force_type:                                   # explicit request (fwd acquire --now --type T)
        order = [t for t in order if t.lower() == force_type.lower()]
    for t in order:
        if any(skip_match(s, t) for s in c["skip"]) or COOLDOWN.get(t, 0) > time.time():
            continue
        # the new GPU must serve at least one waiting job: its gpu_type constraint and its memory
        if not force_type and not any(
                type_ok(j["gpu_type"], t) and mem_gib(t, c["mem"]) >= j["gpu_mem"]
                for j in waiting):
            continue
        for p in c["parts"]:                             # partitions in the configured order (e.g. priority first)
            if free.get((p["name"], t), 0) <= 0 or _blocks().get(p["name"], 0) > time.time():
                continue
            acct = f"-A {p['account']} " if p.get("account") else ""
            excl = f"--exclude={','.join(c['exclude'])} " if c["exclude"] else ""
            rc, out, err = sh(f"sbatch --parsable -p {p['name']} {acct}{excl}--gres=gpu:{t}:1 -c {c['cpus']} "
                              f"--mem={c['memory']} -t {c['tlimit']} -J fwd-auto -o /dev/null --wrap 'sleep infinity'")
            jid = out.strip().split(";")[0]
            if rc or not jid.isdigit():
                event(con, "acquire", f"sbatch {t} on {p['name']} failed: {(err or out).strip()[:200]}")
                continue
            name = f"auto-{t}-{jid}"
            con.execute("INSERT OR REPLACE INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, auto, "
                        "created, partition) VALUES (?,?,?,1,2,'overlap',1,?,?)", (name, jid, t, time.time(), p["name"]))
            event(con, "acquire", f"requested 1x {t} on {p['name']} (job {jid}) for {n} waiting job(s), "
                  f"max {mem_need:.0f} GiB", slack=True)
            return
    ACQ["none_found"] = time.time()                  # armed, but nothing requestable: overflow may kick in
    drain_for_training(con, waiting, c)


def drain_for_training(con, waiting, c):
    """Trainings have priority over the eval pool for capacity. If an exclusive job waits and a partition is
    blocked by our per-user quota, drain ONE eval-pool allocation there (no new jobs; release when empty)."""
    trainings = [j for j in waiting if j["exclusive"] and j["waited"] > 120]
    if not trainings:
        return
    if con.execute("SELECT 1 FROM allocs WHERE auto=1 AND drain=1").fetchone():
        return                                          # one drain at a time
    blocked = _blocks()
    for a in con.execute("SELECT * FROM allocs WHERE auto=1 AND state='RUNNING' AND enabled=1").fetchall():
        if a["partition"] not in blocked:
            continue
        hosts_training = con.execute(f"SELECT 1 FROM jobs WHERE alloc=? AND exclusive=1 AND status IN {ACTIVE}",
                                     (a["name"],)).fetchone()
        if hosts_training:
            continue
        con.execute("UPDATE allocs SET enabled=0, drain=1 WHERE name=?", (a["name"],))
        event(con, "acquire", f"draining eval GPU {a['name']} ({a['partition']}): {trainings[0]['name']} needs the "
              f"quota slot (trainings have priority)", slack=True)
        return


def maybe_release(con):
    c = cfg()
    _, n_ready, _ = ready_unplaced(con)
    # work that is coming: queued GPU jobs waiting on a file whose producer still runs (e.g. evals of a training's
    # next checkpoint). Not "ready", but releasing now would strand them; keep the GPUs until that work is gone.
    upcoming = con.execute(
        f"SELECT COUNT(*) FROM jobs j JOIN jobs p ON p.id = j.producer WHERE j.status='queued' AND j.kind='gpu' "
        f"AND j.wait_file IS NOT NULL AND p.status IN {ACTIVE + ('queued',)}").fetchone()[0]
    for a in con.execute("SELECT * FROM allocs WHERE auto=1 AND state='RUNNING'").fetchall():
        busy = con.execute(f"SELECT COUNT(*) FROM jobs WHERE alloc=? AND status IN {ACTIVE}", (a["name"],)).fetchone()[0]
        if not a["enabled"] and a["drain"] and not busy:         # drained for a training: give the quota back now
            sh(f"scancel {a['jobid']}")
            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
            unblock_partition(a["partition"] or "?")
            event(con, "release", f"{a['name']} drained and released: its quota goes to a waiting training",
                  slack=True)
            continue
        if busy or n_ready or upcoming:
            con.execute("UPDATE allocs SET idle_since=NULL WHERE name=?", (a["name"],))
            continue
        if not a["idle_since"]:
            con.execute("UPDATE allocs SET idle_since=? WHERE name=?", (time.time(), a["name"]))
        elif time.time() - a["idle_since"] > c["idle_min"] * 60:
            sh(f"scancel {a['jobid']}")              # our own auto-acquired allocation only
            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
            event(con, "release", f"{a['name']}: idle {c['idle_min']:.0f} min, queue empty -> released", slack=True)
