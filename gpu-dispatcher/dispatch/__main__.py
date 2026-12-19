"""fwdispatch CLI.  python3 -m dispatch <command>   (from the repo root of any worktree; state in $FWD_HOME)

  submit   --name N --cmd 'python -m scripts.x ...' [--cwd DIR] [--cpu] [--gpu-mem 30] [--exclusive] [--gpu-type H200]
           [--cpus 4] [--est-min 120] [--priority 0] [--after 12,13] [--batch-ladder 64,32,16] [--max-attempts 3]
           [--stall-min 30] [--notify-done] [--requester coding] [--tag cond3] [--env K=V ...] [--hold]
           [--after-file run/model000008000.pt --producer ID]   wait for a checkpoint written by a running job
           spec-only keys: "group" (at most one job of a group per GPU), "token" + "token_limit" + "token_release"
           (at most N started holders whose release job, e.g. the chain's last stage, has not ended)
  submit   --spec jobs.json        list of job dicts (same keys, deps by "after": [id | "@name-in-this-file"],
                                   "after_file": path, "producer": id | "@name")
  status   [--all] [--tag T]       queue table          show ID      one job + failure + log path
  log ID [-n 40]                   tail of a job log    events [-n 30]
  cancel ID..  |  retry ID..  |  hold ID..  |  release ID..  |  prio ID P
  alloc add NAME JOBID [--gpu-type PRO6000] [--max-jobs-per-gpu 4]  |  alloc list  |  alloc enable/disable NAME
  alloc add NAME JOBID --mode step --step-args '--gres=gpu:2' --step-gpu 1 --step-mem 140   (GPU overlap can't see)
  gpus                             last probe per GPU (+ our jobs on it)
  inspect [--dry]                  on-node check of every GPU: processes vs queue, memory/util, step/it-s/loss
                                   progress since the last inspect; stray copies of our jobs are scancelled
  acquire [--now]                  free GPUs by type (config "acquire"); --now requests one allocation
  daemon start | stop | status
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from dispatch.core import ACTIVE, HOME, LOGS, TERMINAL, alive, db, event, kill_job

FIELDS = ("name", "requester", "tag", "cwd", "cmd", "env", "kind", "gpu_mem", "exclusive", "gpu_type", "cpus",
          "est_min", "priority", "deps", "batch_ladder", "max_attempts", "stall_min", "notify_done", "status",
          "wait_file", "producer", "grp", "token", "token_limit", "reserve")


def add_job(con, d, names):
    deps = []
    for x in d.get("after", []) or []:
        if isinstance(x, str) and x.startswith("@"):
            if x[1:] not in names:
                sys.exit(f"unknown dependency {x} (must appear earlier in the spec)")
            deps.append(names[x[1:]])
        else:
            deps.append(int(x))
    row = dict(name=d.get("name") or d["cmd"][:40], requester=d.get("requester"), tag=d.get("tag"),
               cwd=os.path.abspath(d.get("cwd") or os.getcwd()), cmd=d["cmd"], env=json.dumps(d.get("env") or {}),
               kind="cpu" if d.get("cpu") or d.get("kind") == "cpu" else "gpu", gpu_mem=float(d.get("gpu_mem", 20)),
               exclusive=int(bool(d.get("exclusive"))), gpu_type=d.get("gpu_type"), cpus=int(d.get("cpus", 4)),
               est_min=d.get("est_min"), priority=int(d.get("priority", 0)), deps=json.dumps(deps),
               batch_ladder=json.dumps(d["batch_ladder"]) if d.get("batch_ladder") else None,
               max_attempts=int(d.get("max_attempts", 3)), stall_min=float(d.get("stall_min", 30)),
               notify_done=int(bool(d.get("notify_done"))), status="held" if d.get("hold") else "queued",
               wait_file=os.path.abspath(os.path.join(d.get("cwd") or os.getcwd(), d["after_file"]))
               if d.get("after_file") else None,
               producer=(names[d["producer"][1:]] if isinstance(d.get("producer"), str) and d["producer"].startswith("@")
                         else (int(d["producer"]) if d.get("producer") else None)),
               grp=d.get("group"), token=d.get("token"), token_limit=d.get("token_limit"),
               reserve=int(bool(d.get("reserve"))))
    if row["batch_ladder"] and "{batch}" not in row["cmd"]:
        sys.exit("--batch-ladder needs a {batch} placeholder in --cmd")
    if not Path(row["cwd"]).is_dir():
        sys.exit(f"cwd does not exist: {row['cwd']}")
    cur = con.execute(f"INSERT INTO jobs ({', '.join(FIELDS)}, created) VALUES ({', '.join('?' * (len(FIELDS) + 1))})",
                      (*[row[k] for k in FIELDS], time.time()))
    jid = cur.lastrowid
    event(con, "submit", f"{row['name']} by {row['requester'] or '?'} ({row['kind']}"
          + (f", {row['gpu_mem']:.0f} GiB" if row["kind"] == "gpu" else "") + (f", after {deps}" if deps else "") + ")",
          jid)
    names[row["name"]] = jid
    return jid


def fmt_age(t):
    if not t:
        return "-"
    m = (time.time() - t) / 60
    return f"{m:.0f}m" if m < 120 else f"{m / 60:.1f}h"


def cmd_status(con, a):
    q = "SELECT * FROM jobs"
    cond, args = [], []
    if not a.all:
        cond.append(f"(status NOT IN {TERMINAL} OR ended > ?)")
        args.append(time.time() - 6 * 3600)
    if a.tag:
        cond.append("tag=?")
        args.append(a.tag)
    rows = con.execute(q + (" WHERE " + " AND ".join(cond) if cond else "") + " ORDER BY id", args).fetchall()
    print(f"{'id':>4} {'status':9} {'name':34} {'where':16} {'age':>6} {'try':>4}  note/failure")
    for r in rows:
        where = (f"{r['alloc']}:" + (f"gpu{r['gpu']}" if r["kind"] == "gpu" else "cpu")) if r["alloc"] else (
            f"{r['kind']} {r['gpu_mem']:.0f}G" if r["kind"] == "gpu" else "cpu")
        age = fmt_age(r["started"] if r["status"] in ACTIVE else (r["ended"] or r["created"]))
        tries = f"{r['attempts']}" + (f"+{r['preemptions']}p" if r["preemptions"] else "")
        note = r["failure"] if r["status"] in ("failed", "blocked") or (r["status"] == "queued" and r["failure"]) \
            else (r["note"] or "")
        note = note or ""
        print(f"{r['id']:>4} {r['status']:9} {(r['name'] or '')[:34]:34} {where[:16]:16} {age:>6} {tries:>4}  {note[:80]}")
    counts = {s: n for s, n in con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")}
    print("  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def cmd_gpus(con):
    for a in con.execute("SELECT * FROM allocs ORDER BY name"):
        left = a["time_left_min"]
        left = "inf" if left is None or left == float("inf") else f"{left / 60:.1f}h"
        print(f"{a['name']} ({a['jobid']} {a['node'] or '?'}, {a['state'] or '?'}, left {left}, "
              f"{'enabled' if a['enabled'] else 'DISABLED'}, probed {fmt_age(a['probed'])} ago)")
        jobs = con.execute(f"SELECT id, name, gpu, kind FROM jobs WHERE alloc=? AND status IN {ACTIVE}",
                           (a["name"],)).fetchall()
        for g in json.loads(a["probe"] or "[]"):
            mine = [f"#{j['id']}" for j in jobs if j["gpu"] == g["index"]]
            print(f"   gpu{g['index']} {g['name'][:28]:28} {g['used']:6.1f}/{g['total']:.0f} GiB  util {g['util']:3.0f}%  "
                  f"{' '.join(mine)}")
        cpu = [f"#{j['id']}" for j in jobs if j["kind"] == "cpu"]
        if cpu:
            print(f"   cpu  {' '.join(cpu)}")


def daemon_alive():
    pf = HOME / "daemon.pid"
    if not pf.exists():
        return None
    pid, host = pf.read_text().split()[:2]
    hb = HOME / "heartbeat"
    beat = time.time() - float(hb.read_text()) if hb.exists() else None
    return dict(pid=int(pid), host=host, alive=host == socket.gethostname() and alive(int(pid)), beat=beat)


def main():
    p = argparse.ArgumentParser(prog="python3 -m dispatch", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="c", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--spec")
    s.add_argument("--name")
    s.add_argument("--cmd")
    s.add_argument("--cwd")
    s.add_argument("--cpu", action="store_true")
    s.add_argument("--gpu-mem", type=float, default=20)
    s.add_argument("--exclusive", action="store_true")
    s.add_argument("--gpu-type")
    s.add_argument("--cpus", type=int, default=4)
    s.add_argument("--est-min", type=float)
    s.add_argument("--priority", type=int, default=0)
    s.add_argument("--after", default="")
    s.add_argument("--batch-ladder", default="")
    s.add_argument("--max-attempts", type=int, default=3)
    s.add_argument("--stall-min", type=float, default=30)
    s.add_argument("--notify-done", action="store_true")
    s.add_argument("--requester")
    s.add_argument("--tag")
    s.add_argument("--env", nargs="*", default=[], help="K=V for the job (stored in queue.db: never secrets)")
    s.add_argument("--hold", action="store_true")
    s.add_argument("--after-file", help="wait until this file exists and is unchanged for 60 s (relative to --cwd)")
    s.add_argument("--producer", help="job id (or @name in a spec) that writes --after-file: if it ends without the "
                                      "file, this job is blocked instead of waiting forever")
    st = sub.add_parser("status")
    st.add_argument("--all", action="store_true")
    st.add_argument("--tag")
    sh_ = sub.add_parser("show")
    sh_.add_argument("id", type=int)
    lg = sub.add_parser("log")
    lg.add_argument("id", type=int)
    lg.add_argument("-n", type=int, default=40)
    ev = sub.add_parser("events")
    ev.add_argument("-n", type=int, default=30)
    for c in ("cancel", "retry", "hold", "release"):
        x = sub.add_parser(c)
        x.add_argument("ids", type=int, nargs="+")
    pr = sub.add_parser("prio")
    pr.add_argument("id", type=int)
    pr.add_argument("p", type=int)
    al = sub.add_parser("alloc")
    al.add_argument("op", choices=["add", "list", "enable", "disable", "remove", "release", "role"])
    al.add_argument("--role", choices=["eval", "any"], help="op role: 'eval' = never hosts exclusive jobs")
    al.add_argument("name", nargs="?")
    al.add_argument("jobid", nargs="?")
    al.add_argument("--gpu-type")
    al.add_argument("--max-jobs-per-gpu", type=int, default=4)
    al.add_argument("--mode", choices=["overlap", "step"], default="overlap",
                    help="step: a GPU overlap steps can't see, reached by a regular step (one job at a time)")
    al.add_argument("--step-args", default="", help="mode step: extra srun args, e.g. '--gres=gpu:2'")
    al.add_argument("--step-gpu", type=int, help="mode step: CUDA index inside that step")
    al.add_argument("--step-mem", type=float, help="mode step: GPU memory in GiB")
    sub.add_parser("gpus")
    ins = sub.add_parser("inspect")
    ins.add_argument("--dry", action="store_true", help="report only: no scancel of stray copies, no events")
    aq = sub.add_parser("acquire")
    aq.add_argument("--now", action="store_true", help="request one allocation now (ignores the trigger)")
    aq.add_argument("--type", help="with --now: this GPU type only (e.g. a dedicated eval GPU)")
    dm = sub.add_parser("daemon")
    dm.add_argument("op", choices=["start", "stop", "status"])
    a = p.parse_args()
    con = db()

    if a.c == "submit":
        names = {}
        if a.spec:
            specs = json.loads(Path(a.spec).read_text())
            specs = specs if isinstance(specs, list) else [specs]
            con.execute("BEGIN")                  # all or nothing: the daemon never sees half a spec
            ids = [add_job(con, d, names) for d in specs]
            for jid, d in zip(ids, specs):        # token_release may point FORWARD (e.g. to the chain's last job)
                rel = d.get("token_release")
                if rel:
                    rid = names[rel[1:]] if isinstance(rel, str) and rel.startswith("@") else int(rel)
                    con.execute("UPDATE jobs SET token_release=? WHERE id=?", (rid, jid))
            con.execute("COMMIT")
        else:
            if not a.cmd:
                sys.exit("--cmd or --spec required")
            d = dict(vars(a))
            d["after"] = [int(x) for x in a.after.split(",") if x]
            d["batch_ladder"] = [int(x) for x in a.batch_ladder.split(",") if x]
            d["env"] = dict(kv.split("=", 1) for kv in a.env)
            ids = [add_job(con, d, names)]
        print("submitted " + " ".join(f"#{i}" for i in ids))
    elif a.c == "status":
        cmd_status(con, a)
    elif a.c == "show":
        r = con.execute("SELECT * FROM jobs WHERE id=?", (a.id,)).fetchone()
        if not r:
            sys.exit("no such job")
        for k in r.keys():
            v = r[k]
            if k in ("created", "started", "ended", "stall_warned") and v:
                v = time.strftime("%F %T", time.localtime(v))
            print(f"{k:13} {v}")
        print(f"{'log':13} {LOGS / f'{a.id}.log'}")
    elif a.c == "log":
        f = LOGS / f"{a.id}.log"
        print("\n".join(f.read_text(errors="replace").splitlines()[-a.n:]) if f.exists() else "(no log yet)")
    elif a.c == "events":
        for r in reversed(con.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (a.n,)).fetchall()):
            print(f"{time.strftime('%m-%d %H:%M:%S', time.localtime(r['ts']))} {r['kind']:12} "
                  f"{'#' + str(r['job']) if r['job'] else '':5} {r['msg']}")
    elif a.c in ("cancel", "retry", "hold", "release"):
        for i in a.ids:
            r = con.execute("SELECT * FROM jobs WHERE id=?", (i,)).fetchone()
            if not r:
                print(f"#{i}: no such job")
                continue
            if a.c == "cancel":
                if r["status"] in ACTIVE:
                    kill_job(r)
                con.execute("UPDATE jobs SET status='cancelled', ended=?, pid=NULL WHERE id=?", (time.time(), i))
            elif a.c == "retry":
                if r["status"] in ACTIVE:
                    print(f"#{i}: still running")
                    continue
                con.execute("UPDATE jobs SET status='queued', attempts=0, failure=NULL, ended=NULL WHERE id=?", (i,))
                for d in con.execute("SELECT id, deps, producer FROM jobs WHERE status='blocked'").fetchall():
                    if i in json.loads(d["deps"] or "[]") or d["producer"] == i:   # its block was this job's failure
                        con.execute("UPDATE jobs SET status='queued', note=NULL WHERE id=?", (d["id"],))
                        print(f"#{d['id']}: unblocked (waits on #{i})")
            elif a.c == "hold":
                con.execute("UPDATE jobs SET status='held' WHERE id=? AND status='queued'", (i,))
            else:
                con.execute("UPDATE jobs SET status='queued' WHERE id=? AND status IN ('held','blocked')", (i,))
            event(con, a.c, f"#{i} {r['name']}", i)
            print(f"#{i}: {a.c}")
    elif a.c == "prio":
        con.execute("UPDATE jobs SET priority=? WHERE id=?", (a.p, a.id))
    elif a.c == "alloc":
        if a.op == "add":
            if a.mode == "step" and (a.step_gpu is None or not a.step_mem):
                sys.exit("--mode step needs --step-gpu and --step-mem")
            con.execute("INSERT OR REPLACE INTO allocs (name, jobid, gpu_type, max_jobs_per_gpu, enabled, mode, "
                        "step_args, step_gpu, step_mem) VALUES (?,?,?,?,1,?,?,?,?)",
                        (a.name, a.jobid, a.gpu_type, 1 if a.mode == "step" else a.max_jobs_per_gpu, a.mode,
                         a.step_args, a.step_gpu, a.step_mem))
            event(con, "alloc", f"added {a.name} = slurm job {a.jobid}")
        elif a.op in ("enable", "disable"):
            con.execute("UPDATE allocs SET enabled=? WHERE name=?", (int(a.op == "enable"), a.name))
            event(con, "alloc", f"{a.op}d {a.name}")
        elif a.op == "role":
            con.execute("UPDATE allocs SET role=? WHERE name=?", (None if a.role == "any" else a.role, a.name))
            event(con, "alloc", f"{a.name}: role {a.role}")
        elif a.op == "remove":
            con.execute("DELETE FROM allocs WHERE name=?", (a.name,))
        elif a.op == "release":            # only allocations the dispatcher acquired itself
            r = con.execute("SELECT * FROM allocs WHERE name=?", (a.name,)).fetchone()
            if not r or not r["auto"]:
                sys.exit("release: only auto-acquired allocations (yours are never cancelled by fwd)")
            busy = con.execute(f"SELECT COUNT(*) FROM jobs WHERE alloc=? AND status IN {ACTIVE}", (a.name,)).fetchone()[0]
            if busy:
                sys.exit(f"{a.name} still runs {busy} job(s)")
            subprocess.run(["scancel", str(r["jobid"])])
            con.execute("DELETE FROM allocs WHERE name=?", (a.name,))
            event(con, "release", f"{a.name} (job {r['jobid']}) released by hand")
        else:
            cmd_gpus(con)
    elif a.c == "gpus":
        cmd_gpus(con)
    elif a.c == "inspect":
        from dispatch.inspect_gpus import inspect, table
        rows, problems = inspect(con, act=not a.dry)
        print(table(rows, problems))
        print(f"{len(problems)} problem(s)")
    elif a.c == "acquire":
        from dispatch.acquire import cfg, free_gpus, maybe_acquire, ready_unplaced
        from dispatch.gpus import mem_gib, rank
        c = cfg()
        free = free_gpus(c["parts"])
        print(f"acquire enabled={c['enabled']} trigger={c['trigger']} partitions={[p['name'] for p in c['parts']]}")
        for (part, t), n in sorted(free.items(), key=lambda kv: (rank(kv[0][1], c["prio"]), kv[0][0])):
            print(f"  #{rank(t, c['prio']):<2} {t:10} {part:12} free {n:3}  ({mem_gib(t, c['mem'])} GiB)")
        mem, n, _ = ready_unplaced(con)
        print(f"waiting ready GPU jobs: {n} (max {mem:.0f} GiB)")
        if a.now:
            if not n and not a.type:
                sys.exit("nothing waiting: not acquiring (give --type to request standing capacity)")
            maybe_acquire(con, time.time(), force_type=a.type)
    elif a.c == "daemon":
        d = daemon_alive()
        if a.op == "status":
            print("not running" if not d else f"pid {d['pid']} on {d['host']} alive={d['alive']} "
                  f"heartbeat {d['beat']:.0f}s ago" if d['beat'] is not None else f"{d}")
        elif a.op == "start":
            if d and d["alive"]:
                sys.exit(f"already running: pid {d['pid']}")
            if (HOME / "daemon.stop").exists():   # a stale stop request would kill the new daemon at its first tick
                (HOME / "daemon.stop").unlink()
            root = Path(__file__).resolve().parent.parent
            log = open(HOME / "daemon.log", "a")
            subprocess.Popen([sys.executable, "-m", "dispatch.daemon"], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
            time.sleep(2)
            print(f"daemon started (log {HOME / 'daemon.log'}, events {HOME / 'events.log'})")
        else:
            (HOME / "daemon.stop").touch()
            print("stop requested (daemon exits at its next tick; running jobs keep running)")


if __name__ == "__main__":
    main()
