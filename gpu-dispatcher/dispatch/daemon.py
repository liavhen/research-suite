"""fwdispatch daemon: every TICK s reconcile running jobs, handle failures, place queued jobs on free GPUs.

Failure playbook (per finished attempt with a non-zero exit, classified from the attempt's log tail):
  preempted  allocation step cancelled / allocation gone   -> requeue, no attempt charged (cap: 10 preemptions)
  oom        CUDA OOM                                      -> next {batch} of batch_ladder, else gpu_mem x1.5; requeue
  transient  NFS / CUDA-init / NCCL / IO hiccup            -> requeue (charged)
  killed     host OOM-kill / SIGKILL                       -> requeue (charged), cpus x2 hint in note
  code       a Python exception                            -> failed, no retry (a human/agent must look)
  unknown                                                   -> requeue (charged)
A job fails for good when attempts reach max_attempts. Every failure posts an event (+ Slack for terminal ones).
"""
import json
import re
import os
import socket
import sqlite3
import sys
import time

from dispatch.core import (ACTIVE, HOME, LOGS, alive, attempt_files, classify, db, event, kill_job, launch,
                           probe_alloc, read_exit, file_ready)
from dispatch.core import TERMINAL, job_output, last_loss, mark_loss, sh, slurm_jobs, type_ok
from dispatch.digest import maybe_send
from dispatch.gpus import rank as gpu_rank
from dispatch.inspect_gpus import inspect
INSPECT_EVERY, LAST_INSPECT = 30 * 60, [0.0]
from dispatch.acquire import maybe_acquire, maybe_release, overflow_active, unblock_partition

TICK, PROBE_EVERY, RAMP_MIN, MARGIN_GB, MAX_PREEMPT = 20, 120, 5, 3.0, 10   # a tick alone never contacts Slurm
DEEP_EVERY = 600   # s between nvidia-smi probes of an allocation (each one is a Slurm step)
DIRTY = set()      # allocations where a job just ended: re-probe before placing the next one
PIDFILE, HEARTBEAT = HOME / "daemon.pid", HOME / "heartbeat"
PROCS = {}   # job id -> Popen (to reap our children)


def finish(con, j, rc):
    if rc == 0:
        con.execute("UPDATE jobs SET status='done', exit_code=0, ended=?, failure=NULL WHERE id=?", (time.time(), j["id"]))
        event(con, "done", f"{j['name']} ({(time.time() - (j['started'] or time.time())) / 60:.0f} min)", j["id"],
              slack=bool(j["notify_done"]))
        return
    cls, why = classify(j)
    if rc is None and cls in ("unknown", "code"):
        cls, why = "preempted", "step vanished without an exit code"
    upd = dict(exit_code=rc, failure=f"{cls}: {why}", ended=time.time(), pid=None)
    attempts, preempt, status = j["attempts"], j["preemptions"], "queued"
    if cls == "preempted":
        mark_loss()                             # arms capacity acquisition (dispatch/acquire.py)
        preempt += 1
        if preempt > MAX_PREEMPT:
            status = "failed"
    elif cls == "code":
        attempts += 1
        status = "failed"
    else:
        attempts += 1
        if cls == "oom":
            ladder = json.loads(j["batch_ladder"]) if j["batch_ladder"] else []
            upd["gpu_mem"] = min(j["gpu_mem"] * 1.5, 135)     # always ask for more headroom: on a shared GPU the
            if ladder and j["batch_idx"] < len(ladder) - 1:     # OOM is usually the neighbours, not the batch
                upd["batch_idx"] = j["batch_idx"] + 1
                upd["note"] = f"OOM -> batch {ladder[j['batch_idx'] + 1]}, gpu_mem {upd['gpu_mem']:.0f} GiB"
            else:
                upd["note"] = f"OOM -> gpu_mem {upd['gpu_mem']:.0f} GiB"
        if attempts >= j["max_attempts"]:
            status = "failed"
    upd.update(status=status, attempts=attempts, preemptions=preempt)
    con.execute(f"UPDATE jobs SET {', '.join(k + '=?' for k in upd)} WHERE id=?", (*upd.values(), j["id"]))
    terminal = status == "failed"
    event(con, "failed" if terminal else ("preempted" if cls == "preempted" else "retry"),
          f"{j['name']}: {cls}: {why}" + ("" if terminal else f" -> requeued ({upd.get('note', '')})"), j["id"],
          slack=terminal)


def alloc_cpus(a):
    """CPUs of an allocation: CPU jobs are packed up to this many requested CPUs (oversubscribing thrashes)."""
    try:
        return int((slurm_jobs() or {})[str(a["jobid"])]["cpus"])
    except (KeyError, ValueError):
        return 24                                  # unknown (squeue hiccup): old behaviour, ~6 jobs of 4 CPUs


LOST = {}   # job id -> time its srun was first seen gone without an exit code (after a daemon restart)


def reconcile(con, allocs):
    """A step is finished when OUR srun returned (its return code = the step's exit code, or <0 if srun was killed),
    or -- after a daemon restart, when we no longer hold the Popen -- when run_job.sh's exit file appears, or the srun
    is gone / the allocation is gone for > 60 s without one (then: preempted/lost)."""
    for j in con.execute(f"SELECT * FROM jobs WHERE status IN {ACTIVE}").fetchall():
        exitf = attempt_files(j)[0]
        p, rc, finished = PROCS.get(j["id"]), None, False
        if p is not None:
            r = p.poll()
            if r is not None:
                # srun also returns 0 when Slurm drops the allocation ("Timed out waiting for job step"), so only
                # run_job.sh's exit file proves the command ended; without one after 60 s the job was interrupted
                finished, rc = True, (r if r > 0 else read_exit(exitf))
                if rc is None:
                    finished = time.time() - LOST.setdefault(j["id"], time.time()) > 60
        else:
            rc = read_exit(exitf)
            finished = rc is not None
            gone = (j["host"] == socket.gethostname() and not alive(j["pid"])) or \
                (allocs.get(j["alloc"]) or {"state": "GONE"}).get("state") in ("GONE", "PENDING")
            if not finished and gone:
                t0 = LOST.setdefault(j["id"], time.time())
                finished = time.time() - t0 > 60
        if finished and rc == 0:
            out = job_output(j)
            if out and not out["complete"]:         # exit 0 without its output: wait 60 s for the file system
                if time.time() - LOST.setdefault(j["id"], time.time()) <= 60:
                    continue
                rc = 1
                with open(LOGS / f"{j['id']}.log", "a") as fh:
                    fh.write(f"\nRuntimeError: exit 0, but {out['path']} is missing or incomplete\n")
        if finished:
            if rc is None:
                kill_job(j)                     # srun gone: make sure the step is gone too
            PROCS.pop(j["id"], None)
            LOST.pop(j["id"], None)
            DIRTY.add(j["alloc"])
            finish(con, j, rc)
            continue
        log = LOGS / f"{j['id']}.log"
        silent = (time.time() - log.stat().st_mtime) / 60 if log.exists() else 0
        if silent > j["stall_min"] and (not j["stall_warned"] or time.time() - j["stall_warned"] > 3600):
            con.execute("UPDATE jobs SET stall_warned=? WHERE id=?", (time.time(), j["id"]))
            event(con, "stall", f"{j['name']}: log silent {silent:.0f} min", j["id"], slack=True)


def block_orphans(con):
    blocked = {}
    rows = con.execute("SELECT * FROM jobs WHERE status='queued'").fetchall()
    st = {r["id"]: r["status"] for r in con.execute("SELECT id, status FROM jobs")}
    for j in rows:
        bad = [d for d in json.loads(j["deps"] or "[]") if st.get(d) in ("failed", "cancelled", None)]
        if j["wait_file"] and j["producer"] and st.get(j["producer"]) in TERMINAL + (None,) \
                and not file_ready(j["wait_file"], 0):
            bad.append(j["producer"])           # producer ended without writing the file
        if bad:
            con.execute("UPDATE jobs SET status='blocked', note=? WHERE id=?", (f"dep {bad} failed", j["id"]))
            event(con, "blocked", f"{j['name']}: dependency {bad} failed/cancelled", j["id"])
            blocked.setdefault(tuple(bad), []).append(j["id"])
    for bad, ids in blocked.items():              # one summary per failed dependency (goes into the digest)
        event(con, "blocked-summary", f"{len(ids)} job(s) wait on failed/cancelled {list(bad)} "
              f"(#{ids[0]}..#{ids[-1]})", slack=True)


def gpu_view(con, allocs):
    """{(alloc, gpu): dict(total, eff_used, n, excl, type)} from the last probe + our running jobs."""
    view = {}
    running = con.execute(f"SELECT * FROM jobs WHERE status IN {ACTIVE} AND kind='gpu'").fetchall()
    for a in allocs.values():
        if not a["enabled"] or a["state"] != "RUNNING":
            continue
        for g in json.loads(a["probe"] or "[]"):
            view[(a["name"], g["index"])] = dict(total=g["total"], used=g["used"], n=0, excl=False, groups=set(),
                                                 role=a.get("role"), probed=a.get("probed") or 0,
                                                 type=a["gpu_type"] or g["name"], name=g["name"],
                                                 cap=a["max_jobs_per_gpu"], left=a["time_left_min"])
    for j in running:
        v = view.get((j["alloc"], j["gpu"]))
        if v is None:
            continue
        v["n"] += 1
        v["excl"] |= bool(j["exclusive"])
        if not j["exclusive"]:
            v["guest"] = True                     # a non-exclusive job already shares this GPU
        if j["grp"]:
            v["groups"].add(j["grp"])
        if (j["started"] or 0) > v["probed"] - 30:   # started after the last probe saw it: not in "used" yet
            v["used"] += j["gpu_mem"]
    return view


def may_restart(con, j):
    """A job that ran before may still be running unseen (Slurm can lose track of a live step), or have finished that
    way. Never start a second copy: both would write the same files."""
    out = job_output(j)
    if out and out["complete"]:
        con.execute("UPDATE jobs SET status='done', exit_code=0, ended=?, failure=NULL WHERE id=?", (time.time(), j["id"]))
        event(con, "done", f"{j['name']}: finished by its interrupted run", j["id"])
        return False
    return not (out and out["live"])


def schedule(con, allocs):
    st = {r["id"]: r["status"] for r in con.execute("SELECT id, status FROM jobs")}
    queue = [j for j in con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY priority DESC, id")
             if all(st.get(d) == "done" for d in json.loads(j["deps"] or "[]"))
             and (not j["wait_file"] or file_ready(j["wait_file"]))]
    queue = [j for j in queue if not j["started"] or may_restart(con, j)]
    if not queue:
        return
    view = gpu_view(con, allocs)
    overflow = overflow_active(con)               # last resort: one guest beside an exclusive job (acquire.py)
    tokens = {}                                   # token -> in use: started holders whose release job is not over
    for r in con.execute("SELECT j.token, r.status AS rs FROM jobs j LEFT JOIN jobs r ON r.id = j.token_release "
                         f"WHERE j.token IS NOT NULL AND j.status IN {ACTIVE + ('done',)}"):
        if r["rs"] not in TERMINAL:
            tokens[r["token"]] = tokens.get(r["token"], 0) + 1

    disk_full = disk_guard_tripped(con)            # pause new file-producing (token) jobs, don't fail them

    def token_ok(j):
        if j["token"] and disk_full:
            return False
        return not j["token"] or tokens.get(j["token"], 0) < (j["token_limit"] or 1)

    def take_token(j):
        if j["token"]:
            tokens[j["token"]] = tokens.get(j["token"], 0) + 1

    def basic_ok(j, v):
        if j["exclusive"] and v.get("role") == "eval":
            return False                                  # eval-only allocation: never a training
        return type_ok(j["gpu_type"], v["type"], v["name"]) and (j["est_min"] or 0) <= (v["left"] or 0)

    # Pass 1 -- reservations. Each waiting exclusive job (priority order) claims one GPU: an empty one it fits now,
    # else the busy one that empties soonest. Lower/equal-priority jobs never use a claimed GPU; higher-priority jobs
    # use it only when no other GPU fits. So a training gets the next GPU that frees, and strict tiers hold.
    # Non-exclusive jobs flagged "reserve" (urgent, large) claim a GPU the same way, so small lower-priority jobs
    # cannot keep refilling the memory they need (starvation of big jobs by small ones).
    reserv = {}
    for j in queue:
        if j["kind"] != "gpu" or not (j["exclusive"] or j["reserve"]):
            continue
        cands = []
        for k, v in view.items():
            if k in reserv or v["excl"] or not basic_ok(j, v) or v["total"] - MARGIN_GB < j["gpu_mem"]:
                continue
            if j["grp"] and j["grp"] in v["groups"]:
                continue
            if j["exclusive"]:
                cands.append((v["n"] > 0 or v["used"] > 3, v["n"], -gpu_rank(v["name"] or v["type"]), k))
            else:
                free = v["total"] - v["used"] - MARGIN_GB
                cands.append((free < j["gpu_mem"], -free, -gpu_rank(v["name"] or v["type"]), k))
        if cands:
            reserv[min(cands)[3]] = (j["id"], j["priority"])

    cpu_busy = {a: 0 for a in allocs}            # CPUs used by running CPU jobs, per allocation
    for r in con.execute(f"SELECT alloc, cpus FROM jobs WHERE status IN {ACTIVE} AND kind='cpu'"):
        cpu_busy[r["alloc"]] = cpu_busy.get(r["alloc"], 0) + (r["cpus"] or 1)
    for j in queue:
        if not token_ok(j):
            continue
        if j["kind"] == "cpu":
            # a CPU job's gpu_type (optional) pins it to allocations of that type/label, e.g. to keep ADM off a
            # training's allocation whose CPUs the trainer needs
            ok = [a for a in allocs.values() if a["enabled"] and a["state"] == "RUNNING"
                  and cpu_busy.get(a["name"], 0) + (j["cpus"] or 1) <= alloc_cpus(a)
                  and (j["est_min"] or 0) <= (a["time_left_min"] or 0)
                  and (not j["gpu_type"] or type_ok(j["gpu_type"], a["gpu_type"] or ""))]
            if ok:
                a = min(ok, key=lambda a: cpu_busy.get(a["name"], 0))
                PROCS[j["id"]] = launch(con, j, a, None)
                take_token(j)
                cpu_busy[a["name"]] = cpu_busy.get(a["name"], 0) + (j["cpus"] or 1)
            continue
        fits = []
        for (an, gi), v in view.items():
            r = reserv.get((an, gi))
            if r and r[0] != j["id"] and j["priority"] <= r[1]:
                continue                                  # held for an exclusive job of equal/higher priority
            if not basic_ok(j, v):
                continue
            if v["n"] >= v["cap"]:
                continue
            if v["excl"] and not (overflow and not j["exclusive"] and v["n"] < 2 and not v.get("guest")):
                continue
            if j["grp"] and j["grp"] in v["groups"]:      # anti-affinity: one job of a group per GPU
                continue
            free = v["total"] - v["used"] - MARGIN_GB
            if j["exclusive"] and (v["n"] > 0 or v["used"] > 3):
                continue
            if free >= j["gpu_mem"]:
                # 1) not a GPU reserved for someone else (a higher-priority job uses one only if nothing else fits)
                # 2) a GPU without an exclusive job (eval pool) over a guest slot; 3) the faster GPU type
                # (generic ranking); 4) most free memory
                fits.append((0 if r and r[0] != j["id"] else 1, 0 if v["excl"] else 1,
                             -gpu_rank(v["name"] or v["type"]), free, an, gi))
        if not fits:
            continue
        _, _, _, free, an, gi = max(fits)
        PROCS[j["id"]] = launch(con, j, allocs[an], gi)
        take_token(j)
        v = view[(an, gi)]
        if j["grp"]:
            v["groups"].add(j["grp"])
        if v["excl"] and not j["exclusive"]:
            v["guest"] = True
            event(con, "overflow", f"{j['name']} placed beside an exclusive job on {an} gpu{gi} (eval backlog, "
                  f"no capacity to acquire)", j["id"])
        v["n"] += 1
        v["used"] += j["gpu_mem"]
        v["excl"] |= bool(j["exclusive"])


DISK = {"ts": 0.0, "gb": None, "tripped": False}


def disk_guard_tripped(con):
    """config "disk_guard": {"usage_cmd": "<prints used GB first>", "pause_above_gb": N, "every_s": 300}.
    While used > N, jobs holding a token (they write files until their chain ends) are not started."""
    from dispatch.core import config
    g = config().get("disk_guard") or {}
    if not g.get("usage_cmd"):
        return False
    if time.time() - DISK["ts"] > g.get("every_s", 300):
        DISK["ts"] = time.time()
        rc, out, _ = sh(g["usage_cmd"], timeout=120)
        m = re.search(r"(\d+(?:\.\d+)?)", out or "")
        if rc == 0 and m:
            DISK["gb"] = float(m.group(1))
            was, DISK["tripped"] = DISK["tripped"], DISK["gb"] > float(g["pause_above_gb"])
            if DISK["tripped"] != was:
                event(con, "anomaly" if DISK["tripped"] else "disk",
                      f"disk {DISK['gb']:.0f} GB {'>' if DISK['tripped'] else '<='} {g['pause_above_gb']} GB: "
                      f"new file-producing jobs {'paused' if DISK['tripped'] else 'resumed'}", slack=DISK["tripped"])
    return DISK["tripped"]


IDLE_SINCE, IDLE_ALERTED, IDLE_ALERT_S = {}, {}, 300


def idle_alerts(con, allocs):
    """Zero-idle check, every tick: alert when a GPU we hold has no job for > 5 min while a ready queued job of a
    fitting type is waiting (placement constraints, tokens or a bug are keeping it idle)."""
    from dispatch.acquire import ready_unplaced
    view = gpu_view(con, allocs)
    _, _, waiting = ready_unplaced(con)
    now = time.time()
    for key, v in view.items():
        if v["n"] > 0:
            IDLE_SINCE.pop(key, None)
            continue
        since = IDLE_SINCE.setdefault(key, now)
        fit = [j for j in waiting if type_ok(j["gpu_type"], v["type"], v["name"])
               and v["total"] - v["used"] - MARGIN_GB >= j["gpu_mem"]]
        if fit and now - since > IDLE_ALERT_S and now - IDLE_ALERTED.get(key, 0) > 3600:
            IDLE_ALERTED[key] = now
            event(con, "anomaly", f"idle-gpu: {key[0]}:{key[1]} idle {(now - since) / 60:.0f} min while {len(fit)} "
                  f"ready job(s) could run there (e.g. #{fit[0]['id']} {fit[0]['name']})", fit[0]["id"], slack=True)


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    if PIDFILE.exists():
        pid, host = PIDFILE.read_text().split()[:2]
        if host == socket.gethostname() and alive(int(pid)) and int(pid) != os.getpid():
            sys.exit(f"daemon already running: pid {pid} on {host}")
    PIDFILE.write_text(f"{os.getpid()} {socket.gethostname()}\n")
    con = db()
    event(con, "daemon", f"started pid {os.getpid()} on {socket.gethostname()}")
    last_probe = 0.0
    while True:
        try:
            allocs = {a["name"]: dict(a) for a in con.execute("SELECT * FROM allocs")}
            reconcile(con, allocs)
            due = time.time() - last_probe > PROBE_EVERY
            if due or DIRTY or any(a["enabled"] and not a["state"] for a in allocs.values()):
                for a in allocs.values():
                    if not a["enabled"]:               # draining: no probe, but notice when it is gone (an
                        jobs = slurm_jobs()        # intended release, not a loss)
                        if jobs is not None and str(a["jobid"]) not in jobs:
                            con.execute("DELETE FROM allocs WHERE name=?", (a["name"],))
                            event(con, "release", f"{a['name']} released (it was draining)")
                        continue
                    if a["enabled"]:
                        was = a["state"]
                        deep = (a["name"] in DIRTY or was != "RUNNING" or a["probe"] in (None, "[]")
                                or time.time() - (a["probed"] or 0) > DEEP_EVERY)
                        if not (due or deep):
                            continue
                        probe_alloc(con, a, deep)
                        now = con.execute("SELECT state FROM allocs WHERE name=?", (a["name"],)).fetchone()[0]
                        if was and was != now and now != "RUNNING" and not (a.get("auto") and was == "PENDING"):
                            if was == "RUNNING":
                                mark_loss()
                                unblock_partition(a.get("partition") or "")   # our quota there freed up
                            event(con, "alloc", f"{a['name']} ({a['jobid']}): {was} -> {now}", slack=True)
                DIRTY.clear()
                if due:
                    last_probe = time.time()
                allocs = {a["name"]: dict(a) for a in con.execute("SELECT * FROM allocs")}
            block_orphans(con)
            schedule(con, allocs)
            idle_alerts(con, allocs)
            maybe_acquire(con, last_loss())
            maybe_release(con)
            if time.time() - LAST_INSPECT[0] > INSPECT_EVERY:
                LAST_INSPECT[0] = time.time()
                inspect(con)                       # on-node health check (dispatch/inspect_gpus.py)
            maybe_send(con)
            HEARTBEAT.write_text(f"{time.time()}\n")
        except sqlite3.OperationalError as e:   # e.g. a transient "disk I/O error" on a network filesystem:
            import traceback; traceback.print_exc()   # to daemon.log
            try:                                 # drop the connection and reopen it next tick instead of crashing
                con.close()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(TICK)
            con = db()
            try:
                event(con, "daemon-error", f"db error, reconnected: {e!r}"[:300])
            except sqlite3.OperationalError:
                pass
        except Exception as e:   # noqa: BLE001  keep the daemon alive, but say so
            event(con, "daemon-error", repr(e)[:300], slack=True)
        if (HOME / "daemon.stop").exists():
            (HOME / "daemon.stop").unlink()
            event(con, "daemon", "stopped on request (running jobs keep running)")
            try:                                  # only our own pid file (a newer daemon may own it already)
                if PIDFILE.read_text().split()[0] == str(os.getpid()):
                    PIDFILE.unlink()
            except (OSError, IndexError):
                pass
            return
        time.sleep(TICK)


if __name__ == "__main__":
    main()
