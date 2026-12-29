"""fwdispatch core: SQLite job queue, Slurm allocation probing, launching, failure classification.

State lives OUTSIDE any git worktree: $FWD_HOME (default ~/.fwdispatch): queue.db, logs/<id>.log, logs/<id>.exit,
events.log (one JSON line per event, tailed by the supervising Claude session), config.json (slack_webhook, ...).

Pool = Slurm allocations the user already holds (registered with `alloc add`). Jobs run as `srun --overlap` steps
inside them, on one GPU each (CUDA_VISIBLE_DEVICES = index inside the step), or as CPU-only steps.
Stdlib only: run with any python3.
"""
import json
from glob import escape as glob_escape
import os
import re
import shlex
import socket
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("FWD_HOME", Path.home() / ".fwdispatch"))
LOGS = HOME / "logs"
DB = HOME / "queue.db"
EVENTS = HOME / "events.log"
CONFIG = HOME / "config.json"
SLACK_QUEUE = HOME / "slack_queue.jsonl"
RUNNER = Path(__file__).resolve().parent / "run_job.sh"

ACTIVE = ("starting", "running")
TERMINAL = ("done", "failed", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT, requester TEXT, tag TEXT,
  cwd TEXT NOT NULL, cmd TEXT NOT NULL, env TEXT DEFAULT '{}',
  kind TEXT NOT NULL DEFAULT 'gpu',          -- gpu | cpu
  gpu_mem REAL DEFAULT 20,                   -- GiB needed on one GPU
  exclusive INTEGER DEFAULT 0,               -- 1: alone on its GPU (training, timing)
  gpu_type TEXT,                             -- e.g. H200, PRO6000 (NULL: any)
  cpus INTEGER DEFAULT 4,
  est_min REAL,                              -- expected runtime: not placed on an allocation with less time left
  priority INTEGER DEFAULT 0,
  deps TEXT DEFAULT '[]',                    -- job ids that must be done first
  batch_ladder TEXT,                         -- JSON list substituted for {batch} in cmd; OOM steps down
  batch_idx INTEGER DEFAULT 0,
  max_attempts INTEGER DEFAULT 3,            -- failures (transient/oom) before giving up; preemptions don't count
  attempts INTEGER DEFAULT 0, preemptions INTEGER DEFAULT 0,
  stall_min REAL DEFAULT 30,                 -- log silent this long while running -> 'stall' event
  notify_done INTEGER DEFAULT 0,
  status TEXT DEFAULT 'queued',              -- queued|held|blocked|starting|running|done|failed|cancelled
  alloc TEXT, gpu INTEGER, host TEXT, pid INTEGER,
  failure TEXT, exit_code INTEGER, note TEXT,
  created REAL, started REAL, ended REAL, stall_warned REAL
);
CREATE TABLE IF NOT EXISTS allocs (
  name TEXT PRIMARY KEY, jobid TEXT NOT NULL, gpu_type TEXT, enabled INTEGER DEFAULT 1,
  max_jobs_per_gpu INTEGER DEFAULT 4, probe TEXT, probed REAL, state TEXT, time_left_min REAL, node TEXT
);
CREATE TABLE IF NOT EXISTS events (
  ts REAL, kind TEXT, job INTEGER, msg TEXT
);
"""


# ---- storage -------------------------------------------------------------------------------------------------------
def db():
    # The queue executes arbitrary commands as this user: its state must be private (no other user may add jobs or
    # read logs). 0700 on FWD_HOME covers queue.db, logs/, events.log and config.json.
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(HOME, 0o700)
    LOGS.mkdir(exist_ok=True, mode=0o700)
    if CONFIG.exists() and CONFIG.stat().st_mode & 0o077:
        os.chmod(CONFIG, 0o600)             # holds the webhook (a credential)
    con = sqlite3.connect(DB, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(jobs)")}
    for col, typ in (("wait_file", "TEXT"), ("producer", "INTEGER"), ("grp", "TEXT"), ("token", "TEXT"),
                     ("token_limit", "INTEGER"), ("token_release", "INTEGER"), ("launch_tag", "TEXT"),
                     ("reserve", "INTEGER DEFAULT 0")):   # migrations
        if col not in cols:
            con.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typ}")
    acols = {r[1] for r in con.execute("PRAGMA table_info(allocs)")}
    for col, typ in (("mode", "TEXT DEFAULT 'overlap'"), ("step_args", "TEXT"), ("step_gpu", "INTEGER"),
                     ("step_mem", "REAL"), ("auto", "INTEGER DEFAULT 0"), ("created", "REAL"), ("idle_since", "REAL"),
                     ("partition", "TEXT"), ("ran", "INTEGER DEFAULT 0"), ("drain", "INTEGER DEFAULT 0"),
                     ("role", "TEXT")):
        if col not in acols:
            con.execute(f"ALTER TABLE allocs ADD COLUMN {col} {typ}")
    return con


def file_ready(path, settle_s=60):
    """path exists (fresh READDIR, not a cached lookup) and has not changed for settle_s (no half-written ckpts)."""
    p = Path(path)
    try:
        if p.name not in os.listdir(p.parent):
            return False
        return time.time() - p.stat().st_mtime > settle_s
    except OSError:
        return False


def npz_rows(path):
    """Length of the first array of an .npz, from its header only; 0 if the file is missing, partial or unreadable."""
    import ast
    import struct
    import zipfile
    try:
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            if f.read(6) != b"\x93NUMPY":
                return 0
            v1 = f.read(2)[0] == 1
            n = struct.unpack("<H", f.read(2))[0] if v1 else struct.unpack("<I", f.read(4))[0]
            return ast.literal_eval(f.read(n).decode("latin1"))["shape"][0]
    except (OSError, ValueError, KeyError, IndexError, SyntaxError, struct.error, zipfile.BadZipFile):
        return 0


def job_output(j):
    """What a job must have written, from config.json "outputs": [{"cmd": regex with named groups, "file": template,
    "rows": template (.npz only), "defaults": {...}, "live": suffix glob, "live_s": seconds}]. None = no rule, else
    dict(path, complete, live): live = its progress file changed recently, so some copy of the job is still running."""
    for r in config().get("outputs") or []:
        m = re.search(r["cmd"], j["cmd"])
        if not m:
            continue
        g = {**r.get("defaults", {}), **{k: v for k, v in m.groupdict().items() if v is not None}}
        path = Path(j["cwd"]) / r["file"].format(**g)
        try:
            names = os.listdir(path.parent)        # fresh READDIR, see read_exit
        except OSError:
            names = []
        complete = path.name in names and (not r.get("rows") or npz_rows(path) == int(r["rows"].format(**g)))
        live = False
        for p in path.parent.glob(glob_escape(path.name) + r["live"]) if r.get("live") else []:
            try:
                live |= time.time() - p.stat().st_mtime < r.get("live_s", 900)
            except OSError:
                pass
        return dict(path=path, complete=complete, live=live)
    return None


LOSS = HOME / "last_capacity_loss"


def mark_loss():
    LOSS.write_text(f"{time.time()}\n")


def last_loss():
    try:
        return float(LOSS.read_text())
    except (OSError, ValueError):
        return 0.0


def config():
    """config.json: {"slack_webhook": "<url>"}. Secrets live only here (mode 600), never in jobs, logs or the repo."""
    try:
        if CONFIG.stat().st_mode & 0o077:
            os.chmod(CONFIG, 0o600)         # a webhook URL is a credential
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def event(con, kind, msg, job=None, slack=False):
    ts = time.time()
    con.execute("INSERT INTO events VALUES (?,?,?,?)", (ts, kind, job, msg))
    line = json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), "kind": kind, "job": job,
                       "msg": msg})
    with open(EVENTS, "a") as fh:
        fh.write(line + "\n")
    if slack:                      # never sent one by one: batched by dispatch/digest.py (urgent batch / digest)
        with open(SLACK_QUEUE, "a") as fh:
            fh.write(line + "\n")


def notify(text):
    url = config().get("slack_webhook")
    if not url:
        return
    try:
        req = urllib.request.Request(url, data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:   # noqa: BLE001  (never let a notification kill the daemon)
        pass


# ---- slurm ---------------------------------------------------------------------------------------------------------
def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def parse_minutes(s):
    """squeue %L: [days-]hh:mm:ss | mm:ss | UNLIMITED -> minutes (inf for UNLIMITED)."""
    s = s.strip()
    if not s or s in ("UNLIMITED", "NOT_SET", "INVALID"):
        return float("inf")
    d = 0
    if "-" in s:
        d, s = s.split("-", 1)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return int(d) * 1440 + h * 60 + m + sec / 60


SNAP, SNAP_TTL = {"t": 0.0, "rows": {}}, 100.0   # one squeue for all allocations, shared by every caller
GPU_IDX = {}   # slurm job id -> GPU indices (cached while the allocation runs)


def slurm_jobs(fresh=False):
    """{job id: dict(state, left, node, cpus, reason)} of all our Slurm jobs from ONE cached squeue call, or None if
    the controller did not answer (callers must then keep what they know, not assume the job is gone)."""
    if fresh or time.time() - SNAP["t"] > SNAP_TTL:
        rc, out, _ = sh("squeue --me -h -o '%i|%T|%L|%N|%C|%r'")
        if rc != 0:
            return None
        rows = [line.split("|", 5) for line in out.splitlines() if line.count("|") >= 5]
        SNAP.update(t=time.time(), rows={r[0].strip(): dict(zip(("state", "left", "node", "cpus", "reason"), r[1:]))
                                         for r in rows})
    return SNAP["rows"]


def allocated_gpu_idx(jobid):
    """Set of GPU indices (device minors) Slurm assigned to the allocation, from `scontrol show job -d`; empty if
    unknown (then every visible GPU is used)."""
    if GPU_IDX.get(jobid):
        return GPU_IDX[jobid]
    rc, out, _ = sh(f"scontrol show job -d {jobid}")
    idx = set()
    for spec in re.findall(r"GRES=\S*?gpu[^ ]*?\(IDX:([0-9,\-]+)\)", out):
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            idx.update(range(int(lo), int(hi or lo) + 1))
    GPU_IDX[jobid] = idx
    return idx


def probe_alloc(con, a, deep=True):
    """Slurm state (shared squeue snapshot) and, if deep, per-GPU memory as seen INSIDE an overlap step (indices = CUDA
    indices in the step). A deep probe launches a Slurm step, so the daemon does it rarely."""
    jobs = slurm_jobs()
    if jobs is not None and str(a["jobid"]) not in jobs and a["state"] != "GONE":
        jobs = slurm_jobs(fresh=True)              # allocation newer than the snapshot, or really gone
    if jobs is None:
        return None                                # controller unreachable: keep the last known state
    row = jobs.get(str(a["jobid"]))
    if row is None:
        GPU_IDX.pop(a["jobid"], None)
        con.execute("UPDATE allocs SET state='GONE', probed=? WHERE name=?", (time.time(), a["name"]))
        return None
    state, left, node = row["state"], row["left"], row["node"]
    if state != "RUNNING":
        GPU_IDX.pop(a["jobid"], None)              # a requeued job may come back on other GPUs
    elif not deep:
        con.execute("UPDATE allocs SET state=?, time_left_min=?, node=? WHERE name=?",
                    (state, parse_minutes(left), node, a["name"]))
        return json.loads(a["probe"] or "[]")
    gpus = []
    if state == "RUNNING" and a.get("mode") == "step":
        # A GPU that overlap steps cannot see (held by the allocation's own steps): reached by a regular
        # (non-overlap) step with step_args, pinned to CUDA index step_gpu. Not probed (a probe step would queue
        # behind our own job); one job at a time, so its memory is all ours.
        gpus = [dict(index=a["step_gpu"], name=a["gpu_type"] or "GPU", used=0.0, total=a["step_mem"] or 80.0,
                     util=0.0)]
    elif state == "RUNNING":
        # Some nodes expose GPUs of OTHER jobs to our steps (leaky device cgroup). Keep only the GPUs Slurm assigned
        # to this allocation: its GRES IDX list (scontrol -d) = device minors, matched through each GPU's PCI bus.
        q = ("nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,pci.bus_id "
             "--format=csv,noheader,nounits; echo @@MINOR; for d in /proc/driver/nvidia/gpus/*; do "
             "echo \"$(basename $d) $(grep -i 'Device Minor' $d/information | awk '{print $NF}')\"; done")
        rc, out, err = sh(f"srun --overlap --jobid {a['jobid']} --cpu-bind=none -c1 -n1 bash -c {shlex.quote(q)}",
                          timeout=90)
        smi, _, minors_txt = out.partition("@@MINOR")
        minor = {}
        for line in minors_txt.split("\n"):
            f = line.split()
            if len(f) == 2 and f[1].isdigit():
                minor[f[0].lower()[-12:]] = int(f[1])
        owned = allocated_gpu_idx(a["jobid"])
        for line in smi.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) == 6 and f[0].isdigit():
                m = minor.get(f[5].lower()[-12:])
                if owned and m is not None and m not in owned:
                    continue                       # visible but not ours
                gpus.append(dict(index=int(f[0]), name=f[1], used=float(f[2]) / 1024, total=float(f[3]) / 1024,
                                 util=float(f[4]), minor=m))
    if state == "RUNNING":
        con.execute("UPDATE allocs SET ran=1 WHERE name=?", (a["name"],))
    con.execute("UPDATE allocs SET state=?, time_left_min=?, node=?, probe=?, probed=? WHERE name=?",
                (state, parse_minutes(left), node, json.dumps(gpus), time.time(), a["name"]))
    return gpus


# ---- launching -----------------------------------------------------------------------------------------------------
def type_ok(gpu_type, *names):
    """A job's gpu_type constraint ('' = any; 'PRO6000|H200' = either) against a GPU's type/name strings."""
    types = [t for t in (gpu_type or "").lower().split("|") if t]
    hay = " ".join(n or "" for n in names).lower()
    return not types or any(t in hay for t in types)


def attempt_files(j, tag=None):
    """Per-LAUNCH exit/step files, named by a unique launch tag (ms timestamp). Never reused, even after `fwd retry`
    resets the attempt counter, so an old exit file can never be mistaken for the running launch's."""
    keys = j.keys() if hasattr(j, "keys") else j
    tag = tag or (j["launch_tag"] if "launch_tag" in keys and j["launch_tag"] else j["attempts"] + j["preemptions"])
    return LOGS / f"{j['id']}.{tag}.exit", LOGS / f"{j['id']}.{tag}.step"


def job_cmd(j):
    cmd = j["cmd"]
    if j["batch_ladder"]:
        ladder = json.loads(j["batch_ladder"])
        cmd = cmd.replace("{batch}", str(ladder[min(j["batch_idx"], len(ladder) - 1)]))
    return cmd


def launch(con, j, a, gpu):
    """Detached `srun --overlap` step running run_job.sh (writes logs/<id>.exit on exit)."""
    env = json.loads(j["env"] or "{}")
    env.update(FWD_JOB_ID=str(j["id"]), FWD_ATTEMPT=str(j["attempts"] + j["preemptions"]))
    tag = str(int(time.time() * 1000))
    env["FWD_LAUNCH_TAG"] = tag
    # torchrun / torch.distributed rendezvous: one port per job, or jobs sharing a node collide on 29500
    port = str(20000 + (j["id"] * 7) % 20000)
    env.setdefault("MASTER_PORT", port)
    env.setdefault("PET_MASTER_PORT", port)
    if j["kind"] == "gpu":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    exports = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    inner = f"cd {shlex.quote(j['cwd'])} && export {exports} && {job_cmd(j)}"
    log = LOGS / f"{j['id']}.log"
    exitf, _ = attempt_files(j, tag)   # fresh name per launch; never stat'ed early (NFS caches negative lookups)
    with open(log, "a") as fh:            # env VALUES are never written to logs (only their names)
        fh.write(f"\n===== fwdispatch attempt {j['attempts'] + j['preemptions'] + 1}  {time.strftime('%F %T')}  "
                 f"alloc {a['name']} gpu {gpu}  env: {' '.join(sorted(env))}\n===== cd {j['cwd']} && {job_cmd(j)}\n")
    if a.get("mode") == "step":    # regular step: gets the GPUs overlap steps can't see; blocks other such steps
        srun = ["srun", "--jobid", str(a["jobid"]), *shlex.split(a["step_args"] or ""), "--cpu-bind=none", "-n1",
                "-c", str(j["cpus"]), "bash", str(RUNNER), str(exitf), inner]
    else:
        srun = ["srun", "--overlap", "--jobid", str(a["jobid"]), "--cpu-bind=none", "-n1", "-c", str(j["cpus"]),
                "bash", str(RUNNER), str(exitf), inner]
    p = subprocess.Popen(srun, stdout=open(log, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    con.execute("UPDATE jobs SET status='running', alloc=?, gpu=?, host=?, pid=?, started=?, stall_warned=NULL, "
                "launch_tag=? WHERE id=?", (a["name"], gpu if j["kind"] == "gpu" else None, socket.gethostname(),
                                            p.pid, time.time(), tag, j["id"]))
    event(con, "start", f"{j['name']} on {a['name']}" + (f" gpu{gpu}" if j["kind"] == "gpu" else " (cpu)"), j["id"])
    return p


def read_exit(exitf):
    """Exit code from run_job.sh's file, or None. Lists the directory first: a fresh READDIR sees files written on
    other nodes that a cached negative lookup (exists/stat) would miss."""
    try:
        if exitf.name not in os.listdir(exitf.parent):
            return None
        return int(exitf.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True


def kill_job(j):
    """Stop OUR srun (its own process group), then scancel OUR step (recorded by run_job.sh) in case srun is gone
    but the step lives on (e.g. srun SIGKILLed)."""
    if j["pid"] and j["host"] == socket.gethostname() and alive(j["pid"]):
        try:
            os.killpg(j["pid"], 15)
        except ProcessLookupError:
            pass
    stepf = attempt_files(j)[1]
    if stepf.exists():
        step = stepf.read_text().split()[0]
        if re.fullmatch(r"\d+\.\d+", step):
            sh(f"scancel {step}")


# ---- failure classification ----------------------------------------------------------------------------------------
PATTERNS = [   # (class, regex) -- first match on the log tail of the last attempt wins
    ("oom", r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation"),
    ("preempted", r"DUE TO PREEMPTION|DUE TO TIME LIMIT|Force Terminated|STEP \S+ ON \S+ CANCELLED|"
                  r"Job step aborted|step creation (temporarily )?disabled|Unable to create step|"
                  r"Job \d+ no longer exists|Invalid job id specified|NODE_FAIL"),
    ("transient", r"EADDRINUSE|address already in use|No CUDA GPUs are available|Stale file handle|Input/output error|NCCL error|"
                  r"Connection (reset|refused|timed out)|Temporary failure in name resolution|"
                  r"CUDA error: (an illegal memory access|unspecified launch failure)|ECC error|Xid|"
                  r"BlockingIOError|Too many open files|EOFError"),
    ("killed", r"\bKilled\b|oom-kill|exit code 137"),
]


def classify(j):
    log = LOGS / f"{j['id']}.log"
    try:
        txt = log.read_text(errors="replace")
    except OSError:
        return "unknown", ""
    txt = txt[txt.rfind("===== fwdispatch attempt"):][-20000:]
    for cls, pat in PATTERNS:
        m = re.search(pat, txt)
        if m:
            return cls, m.group(0)
    tb = re.findall(r"^\w*(?:Error|Exception)\b.*$", txt, re.M)
    return ("code", tb[-1][:200]) if tb else ("unknown", txt.strip().splitlines()[-1][:200] if txt.strip() else "")
