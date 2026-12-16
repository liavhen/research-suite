"""On-node health inspection: what is REALLY running on every GPU of the pool, vs what the queue believes.

For each RUNNING allocation, one overlap step reads nvidia-smi (memory, utilization, compute processes) and the
FWD_* environment of each GPU process (/proc/<pid>/environ, same user). Every GPU process is matched to its job
through FWD_JOB_ID + FWD_LAUNCH_TAG. For each running job, the log tail gives step / it/s / loss, and progress is
compared with the previous inspection.

Problems flagged (and handled where safe):
  missing    a running GPU job with no process on its GPU (more than 5 min after start)
  duplicate  a 2nd copy of a job (other launch tag): its step is scancelled (ours, by step id)
  orphan     a process of a job that is not running any more: its step is scancelled
  foreign    a GPU process without FWD_JOB_ID: reported only (someone else's, or started by hand)
  idle       our job's GPU below 5% utilization on two inspections in a row
  stuck      100% utilization with under 1 GiB used
  no-progress  the step did not advance since the previous inspection (>= 8 min apart)
  nan        loss is nan/inf in the log tail
"""
import json
import re
import shlex
import time

from dispatch.core import ACTIVE, HOME, LOGS, attempt_files, event, read_exit, sh

STATE = HOME / "inspect_state.json"
STEP_RE = re.compile(r"\bstep\s*[:=]?\s*(\d+)", re.I)
ITS_RE = re.compile(r"([\d.]+)\s*it/s")
LOSS_RE = re.compile(r"\bloss\s*[:=]?\s*([-+\d.eE]+|nan|inf)", re.I)

PROBE = r"""
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
echo '@@APPS'
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits
echo '@@ENV'
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  e=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -E '^(FWD_JOB_ID|FWD_LAUNCH_TAG|SLURM_JOB_ID|SLURM_STEP_ID)=' | tr '\n' ' ')
  echo "$p $e"
done
"""


def _log_stats(jid):
    try:
        txt = (LOGS / f"{jid}.log").read_text(errors="replace")[-30000:]
    except OSError:
        return {}
    txt = txt[txt.rfind("===== fwdispatch attempt"):]
    out = {}
    steps = STEP_RE.findall(txt)
    if steps:
        out["step"] = int(steps[-1])
    its = ITS_RE.findall(txt)
    if its:
        out["its"] = float(its[-1])
    loss = LOSS_RE.findall(txt)
    if loss:
        out["loss"] = loss[-1]
    return out


def inspect(con, act=True):
    """Returns (rows, problems). rows: one per GPU; problems: list of (kind, msg, job id or None)."""
    prev = {}
    try:
        prev = json.loads(STATE.read_text())
    except (OSError, ValueError):
        pass
    now = time.time()
    jobs = {j["id"]: j for j in con.execute(f"SELECT * FROM jobs WHERE status IN {ACTIVE}")}
    rows, problems, seen_jobs, state = [], [], {}, {"ts": now, "jobs": {}, "idle": {}, "stuck": {}, "foreign": {}, "missing": {}}
    for a in con.execute(f"SELECT * FROM allocs WHERE state='RUNNING' AND (enabled=1 OR name IN "
                         f"(SELECT alloc FROM jobs WHERE status IN {ACTIVE}))"):   # held allocs with jobs too
        if a["mode"] == "step":
            continue                   # reachable only by a blocking regular step: not probed
        rc, out, _ = sh(f"srun --overlap --jobid {a['jobid']} --cpu-bind=none -c1 -n1 bash -c {shlex.quote(PROBE)}",
                        timeout=120)
        if rc:
            problems.append(("probe", f"{a['name']}: probe failed", None))
            continue
        part = out.split("@@APPS")
        gpus = [l.split(", ") for l in part[0].strip().splitlines() if l.count(",") == 4]
        apps_env = part[1].split("@@ENV") if len(part) > 1 else ["", ""]
        apps = [l.split(", ") for l in apps_env[0].strip().splitlines() if l.count(",") == 2]
        envs = {}
        for l in apps_env[1].strip().splitlines():
            f = l.split()
            if f:
                envs[f[0]] = dict(kv.split("=", 1) for kv in f[1:] if "=" in kv)
        ours = {g["index"] for g in json.loads(a["probe"] or "[]")}   # probe keeps only Slurm-assigned GPUs
        for g in gpus:
            idx, uuid, used, total, util = int(g[0]), g[1], float(g[2]) / 1024, float(g[3]) / 1024, float(g[4])
            if ours and idx not in ours:
                continue                           # another job's GPU, visible through a leaky device cgroup
            procs = []
            for app in apps:
                if app[0] != uuid:
                    continue
                pid, mem = app[1], float(app[2]) / 1024
                e = envs.get(pid, {})
                procs.append(dict(pid=pid, mem=mem, job=int(e["FWD_JOB_ID"]) if e.get("FWD_JOB_ID") else None,
                                  tag=e.get("FWD_LAUNCH_TAG"), step=f"{e.get('SLURM_JOB_ID')}.{e.get('SLURM_STEP_ID')}"))
            expected = [j for j in jobs.values() if j["alloc"] == a["name"] and j["gpu"] == idx and j["kind"] == "gpu"]
            labels = []
            for p in procs:
                j = jobs.get(p["job"]) if p["job"] else None
                if p["job"] is None:              # flag only if the same pid is seen twice (an exiting process has
                    fkey = f"{a['name']}:{idx}:{p['pid']}"      # an unreadable environment for a moment)
                    state.setdefault("foreign", {})[fkey] = prev.get("foreign", {}).get(fkey, 0) + 1
                    if state["foreign"][fkey] >= 2:
                        problems.append(("foreign", f"{a['name']}:{idx}: pid {p['pid']} ({p['mem']:.0f} GiB) is not "
                                                    f"a fwd job", None))
                    labels.append(f"foreign:{p['pid']}")
                elif j is None or (j["launch_tag"] and p["tag"] and p["tag"] != j["launch_tag"]):
                    kind = "orphan" if j is None else "duplicate"
                    problems.append((kind, f"{a['name']}:{idx}: #{p['job']} stray copy (step {p['step']}, "
                                           f"{p['mem']:.0f} GiB)" + (" -> scancelled" if act else ""), p["job"]))
                    if act and re.fullmatch(r"\d+\.\d+", p["step"]):
                        sh(f"scancel {p['step']}")          # our own stray step
                    labels.append(f"{kind}:#{p['job']}")
                else:
                    seen_jobs.setdefault(p["job"], []).append(p)
                    labels.append(f"#{p['job']}")
            row = dict(alloc=a["name"], gpu=idx, used=used, total=total, util=util, procs=labels, jobs=[])
            key = f"{a['name']}:{idx}"
            if expected and util < 5:
                ids = sorted(j["id"] for j in expected)        # idle only if the SAME jobs sat idle twice
                before = prev.get("idle", {}).get(key) or {}
                n = before.get("n", 0) + 1 if isinstance(before, dict) and before.get("ids") == ids else 1
                state["idle"][key] = {"n": n, "ids": ids}
                if n >= 2:
                    problems.append(("idle", f"{key}: {util:.0f}% util with {len(expected)} job(s) on it", None))
            if util >= 99 and used < 1:                    # stuck only if seen twice (a job may be exiting)
                state.setdefault("stuck", {})[key] = prev.get("stuck", {}).get(key, 0) + 1
                if state["stuck"][key] >= 2:
                    problems.append(("stuck", f"{key}: 100% util but {used:.1f} GiB used", None))
            for j in expected:
                st = _log_stats(j["id"])
                pj = prev.get("jobs", {}).get(str(j["id"]), {})
                st["ts"] = now
                state["jobs"][str(j["id"])] = st
                row["jobs"].append((j, st))
                still = con.execute("SELECT * FROM jobs WHERE id=?", (j["id"],)).fetchone()
                exited = still is not None and read_exit(attempt_files(still)[0]) is not None
                try:                                       # its log moved in the last 2 min: likely just finishing
                    exited = exited or now - (LOGS / f"{j['id']}.log").stat().st_mtime < 120
                except OSError:
                    pass
                if j["id"] not in seen_jobs and now - (j["started"] or now) > 300 and still and \
                        still["status"] in ACTIVE and not exited:   # it may have just finished (not reconciled yet)
                    mk = str(j["id"])                      # twice in a row: some stages leave the GPU (CPU phase)
                    state.setdefault("missing", {})[mk] = prev.get("missing", {}).get(mk, 0) + 1
                    if state["missing"][mk] >= 2:
                        problems.append(("missing", f"{key}: #{j['id']} {j['name']} has no process on its GPU",
                                         j["id"]))
                if st.get("loss") in ("nan", "inf", "-inf") or (st.get("loss") or "").lower() in ("nan", "inf"):
                    problems.append(("nan", f"#{j['id']} {j['name']}: loss {st['loss']}", j["id"]))
                try:                                   # the log itself must also be silent since the last check
                    log_quiet = (LOGS / f"{j['id']}.log").stat().st_mtime < pj.get("ts", now)
                except OSError:
                    log_quiet = True
                if (pj.get("step") is not None and st.get("step") is not None and now - pj.get("ts", now) >= 480
                        and st["step"] <= pj["step"] and pj.get("launch") == j["launch_tag"] and log_quiet):
                    problems.append(("no-progress", f"#{j['id']} {j['name']}: step {st['step']} unchanged for "
                                                    f"{(now - pj['ts']) / 60:.0f} min", j["id"]))
                st["launch"] = j["launch_tag"]
            rows.append(row)
    if act:                         # a --dry (manual) look must not change the daemon's comparison baseline
        STATE.write_text(json.dumps(state))
    for kind, msg, jid in problems:
        if act:
            event(con, "anomaly", f"{kind}: {msg}", jid, slack=kind not in ("foreign",))
    return rows, problems


def table(rows, problems):
    """Per-GPU table: GPU, job, step, it/s, loss, memory, utilization, status."""
    lines = [f"{'GPU':24} {'job':34} {'step':>7} {'it/s':>5} {'loss':>8} {'mem GiB':>10} {'util':>5}  status"]
    flags = {}                                  # GPU-level problems only (job-level ones go on the job's row)
    for kind, msg, jid in problems:
        if jid is None:
            flags.setdefault(":".join(msg.split(":")[:2]), []).append(kind)
    keys = set()
    for r in rows:
        key = f"{r['alloc']}:{r['gpu']}"
        keys.add(key)
        f = flags.get(key, [])
        jobs = r["jobs"] or [(None, {})]
        for i, (j, st) in enumerate(jobs):
            name = f"#{j['id']} {j['name']}"[:34] if j else ("(no job)" if not r["procs"] else ",".join(r["procs"]))
            jf = [k for k, m, jid in problems if j and jid == j["id"]]
            gf = f if i == 0 else []
            status = "PROBLEM: " + ",".join(sorted(set(gf + jf))) if (gf or jf) else "OK"
            mem = f"{r['used']:.1f}/{r['total']:.0f}" if i == 0 else ""
            util = f"{r['util']:.0f}%" if i == 0 else ""
            lines.append(f"{key if i == 0 else '':24} {name:34} {str(st.get('step', '-')):>7} "
                         f"{str(st.get('its', '-')):>5} {str(st.get('loss', '-'))[:8]:>8} {mem:>10} {util:>5}  {status}")
    lines += [f"  ! {k}: {m}" for k, m, _ in problems if ":".join(m.split(":")[:2]) not in keys]
    return "\n".join(lines)
