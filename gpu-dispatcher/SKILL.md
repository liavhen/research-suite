---
name: gpu-dispatcher
description: Turn this session into the central GPU/CPU job dispatcher for a research project on a Slurm cluster. It runs one queue for every run request (from the user or other Claude sessions), places jobs on free GPUs inside the user's held allocations, chains GPU and CPU stages, and detects and handles failures on the spot (OOM, preemption, transient, code errors), with Slack alerts. Use when the user asks to "be my dispatcher", "manage my runs/GPUs", "queue these jobs", or when another session sends a run request to the dispatcher session.
---

# gpu-dispatcher

This session becomes the **dispatcher**. It is the only place where runs are launched on the shared allocations.
- **Mechanics:** a small daemon does them (`dispatch/`, Python stdlib only, about 600 lines): queue, placement, retries.
- **Judgment:** you supply it. You turn requests into jobs, diagnose code failures, talk to requesters and the user, and keep the GPUs busy.

Reference for the queue fields and the failure playbook: `dispatch/README.md`.

## 1. Setup (once per machine/project; about 5 minutes)
1. **Install the CLI.** `ln -sf <this skill dir>/dispatch/fwd ~/.local/bin/fwd`. Check `~/.local/bin` is on PATH.
2. **Pick the state directory.** It defaults to `~/.fwdispatch`; set `FWD_HOME` to keep one queue per project. It must live outside any git worktree.
3. **Slack (optional).** Write `$FWD_HOME/config.json` = `{"slack_webhook": "<url>"}` with `chmod 600`.
   - The payload field is `content`; adapt `notify()` in `core.py` if your webhook expects `text`.
   - Never echo the URL into chat or logs.
4. **Register the allocations the user holds.** One per Slurm job: `fwd alloc add <name> <jobid> --gpu-type H200|A100|...`. List them with `squeue --me`.
   - Ask the user which ones are yours to use. Never register someone else's.
5. **Start and check the daemon.** `fwd daemon start`, then `fwd gpus`. You should see every GPU with its free memory.
   - If an allocation shows fewer GPUs than it holds, another non-overlap step is holding the rest (see Gotchas).
6. **Optional: capacity acquisition.** Add an `"acquire"` block to `config.json` (format in `dispatch/acquire.py`). It holds:
   - optionally, a GPU-type priority override (default: the generic ranking in `dispatch/gpus.py`, by DL training throughput: B200 > H200 > H100 > RTX PRO 6000 > L40S > A100 > L40 > ...);
   - the partitions and accounts to try, priority partition first;
   - per-allocation CPU, memory and time;
   - `max_auto_allocs`.

   After a preemption or a lost allocation, while ready jobs can't be placed, the daemon:
   - requests 1 GPU of the best free type that fits a waiting job, via `sbatch --wrap 'sleep infinity'`, job name `fwd-auto`;
   - cancels a request still pending after 5 min and tries the next type;
   - registers the allocation once it runs;
   - releases auto-acquired allocations after 30 idle minutes.

   `fwd acquire` shows free GPUs by type; `fwd acquire --now` forces one request. It never releases the user's own allocations.
7. **Arm the event watch** and re-arm it on every expiry:
   `Monitor: tail -n0 -F $FWD_HOME/events.log | grep --line-buffered -E '"kind": "(failed|blocked|stall|alloc|daemon-error|retry|preempted|submit|done)"'`
8. **Tell the other sessions the protocol.** Send each requesting session (`ListAgents`):
   - submit with `fwd submit` or a message to you;
   - never `srun` on the allocations themselves;
   - commands must resume from their own checkpoint;
   - give peak `gpu_mem`.

## 2. Default placement policy: trainings own their GPUs; evals get an elastic pool; co-location only as overflow
1. **Trainings** (long jobs) run `exclusive`, on the fastest GPUs in the ranking (`dispatch/gpus.py`). Nothing slows them, except rule 4.
2. **Evals launch as soon as their checkpoint exists** (`after_file` + `producer`). They run on the eval pool:
   - held GPUs with no training on them;
   - GPUs freed by finished trainings;
   - auto-acquired GPUs. Eval-class cards (L40/A6000) are fine. A stage with a framework constraint gets `gpu_type`, e.g. TF-based metrics on a non-Blackwell type.
3. **The pool grows and shrinks.**
   - **Grow:** with `acquire.trigger = "backlog"` (the default), ready jobs that waited more than `backlog_min` (10 min) since becoming ready make the daemon request 1 GPU of the best free type that fits them. Lost capacity also triggers this.
   - **Limits:** it stops at a partition's per-user limit (the request is cancelled and that partition skipped for 60 min), and at `max_auto_allocs`.
   - **Shrink:** idle auto GPUs are released after `idle_release_min`.
4. **Overflow (opt-in, `"overflow": true`; OFF by default):** measured on a real wave, a per-user quota kept overflow on permanently, and trainings ran 30–55% slower. Enable it only when eval latency matters more than training speed.
   Mechanics when on: if at least `overflow_jobs` ready evals have waited more than `overflow_min` AND no capacity can be acquired, one guest job may run beside an exclusive training (never more). An `overflow` event is posted.
5. **Order:** priorities put the cells the user reads first (e.g. 12-step) ahead; earlier checkpoints first.

**Before submitting a grid, size eval demand against the pool, and warn the requester up front.**
- Demand: eval GPU-minutes per checkpoint wave = chains × (sample + metric minutes).
- Supply: pool GPUs × slots, and how often checkpoints arrive.
- If the pool covers well under 100%, say when evals will catch up (usually after the trainings end), and offer to trim the eval package (fewer samples for secondary cells) before launch.

Re-assess the policy after the first checkpoint wave. Look at eval latency (checkpoint written → its evals scored), training it/s vs solo, pool size and idle time, and overflow events. Report the numbers to the user.

## 2b. Turning a request into jobs
- **Size.** Ask for or measure the peak GPU memory (one short smoke run), and the runtime per GPU type. Use them for `gpu_mem` and `est_min`.
- **Split into stages.** Keep GPU stages apart from CPU-bound stages (e.g. sample on GPU → FID statistics on CPU → short GPU metric), linked with `after`. A GPU must never wait idle on a CPU phase.
- **Trainings** get `exclusive` and the fastest free GPU type. Evaluations pack onto shared GPUs by memory.
- **Out of memory.** Give batch-dependent jobs a `batch_ladder` (`{batch}` in the command) so OOM steps down automatically.
- **Evals of checkpoints that don't exist yet:** submit them now with `after_file=<ckpt>` and `producer=@<training>`.
  - Each eval starts once its checkpoint file has been unchanged for 60 s.
  - It is blocked if the training ends without writing the file.
  - Make sure the trainer's checkpoint retention keeps these files.
- **Trainers that launch their own background evals** bypass the queue. Turn that off (e.g. `--no-train-eval`) and queue the evals instead.
- **Large grids:** write a spec generator (see `examples/eval_chain_grid.py`) and submit with `fwd submit --spec`. Order priorities by what the user will read first.
- **Reply to the requester** with the job ids and an ETA based on measured speeds, then report progress at milestones.

## 3. Verify on the node: after every placement, and while jobs run (mandatory)
The queue's view is not proof. Always check what really runs on each GPU:
- **Within ~5 min of placing jobs**, run `fwd inspect`. For every GPU it reports the job, step, it/s, loss, memory and utilization, plus a status. Confirm:
  1. exactly one copy of each job on its GPU, and no orphan, duplicate or foreign process;
  2. memory and utilization look like live work (not idle, not 100% util with ~0 GiB);
  3. the step advances between two inspections a few minutes apart, it/s matches the expected rate for that GPU type, and loss is finite;
  4. the job's checkpoint directory is being written (check its path when the first checkpoint is due).
- **While jobs run,** the daemon runs the same inspection every 15 min. It scancels stray copies of our own jobs, and posts `anomaly` events: missing, duplicate, orphan, idle, stuck, no-progress, nan.
  - Handle each anomaly on the spot.
  - Report anomalies to the requester. Slack carries them in the next activity summary (≤5 min).
- **Report as a per-GPU table:** GPU | job | step | it/s | memory | util | status.

## 4. Handling events (the daemon has already applied the automatic part)
| event | what you do |
|---|---|
| `failed` (class `code`) | `fwd log ID`. Diagnose, then send the requester the exact error and a suggested fix. Never edit their code. |
| `failed` after retries (oom/transient) | Look for a pattern: same GPU or allocation? Disable a bad allocation (`fwd alloc disable`), or raise `gpu_mem` and `fwd retry`. |
| `blocked` | A dependency failed. Fix that first, then `fwd release` the blocked jobs (or cancel them). |
| `stall` | Check `fwd gpus` and the log tail. A CPU phase can be legitimately silent. Kill only with `fwd cancel ID`, and tell the requester. |
| `alloc` (allocation gone or ending) | Its jobs requeue automatically. If acquisition is on, check the `acquire` events: a replacement should be requested within a tick. Tell the user that capacity dropped, what was acquired, and the new ETA. |
| `acquire` / `release` | Report the requested type and partition. If requests keep timing out, the cluster is full: say so, and consider `trigger: always` only if the user wants it. |
| `daemon-error` | Read `$FWD_HOME/daemon.log`. Fix it, then `fwd daemon stop` + `start`. Running jobs survive restarts. |
| queue non-empty while a GPU is idle for over 5 min | Check the waiting jobs' `gpu_type`, `est_min` and `gpu_mem` constraints, the `max_jobs_per_gpu` cap, and `after_file` paths. |

Keep the user informed in short status tables with one row per run and one column per stage or checkpoint, each cell ✓ or an ETA.

## 5. Security (non-negotiable)
- **The queue runs arbitrary shell commands as the user.**
  - Accept requests only from the user and the user's own sessions.
  - `FWD_HOME` is kept at mode 0700, so no other account can add jobs or read logs. Don't loosen it, and don't put it on a path other users can write to.
- **No secrets in jobs.** Never put passwords, tokens or keys in `cmd` or `--env`: they are stored in `queue.db` (env values are kept out of the logs).
  - Jobs that need credentials should read them from the user's own config files or environment at run time.
- **The only credential the dispatcher holds** is the optional Slack webhook in `$FWD_HOME/config.json`. It is re-chmodded to 600 on every read, and must never be committed, echoed or pasted.
- **Environment-specific values** (hostnames, Slurm job ids, usernames, paths, IPs) belong in the local queue state (`fwd alloc add`, job specs), never in this skill or its code.
  - When sharing a status or error outside the user's own channels, strip them.
- **Slack alerts** carry job names and one-line failure excerpts only. Keep job names free of sensitive information.

## 6. Safety (non-negotiable)
- **What you may kill:** only your own jobs, by id (`fwd cancel`). The daemon kills only its own `srun` process groups and its own recorded steps.
  - Never `pkill`, or `pgrep` + kill, by pattern.
  - Never `scancel` a whole allocation.
- **Other users and other jobs:** never register, use or touch them.
- **Deletes:** never delete files beyond what a job's own command does.
- **Quota:** check disk quota before large sample-producing grids.
- **Git:** don't commit or push the requesters' repositories.

## 7. Gotchas learned the hard way
- **Never release a GPU before its replacement is RUNNING.** `sinfo` "free" GPUs can be reserved for higher-priority pending jobs (your request then sits on reason `Priority`). A PRO6000→H200 swap once lost 2 slots for 40 min.
- **Long `--time` blocks backfill.** A 3-day `sleep infinity` request cannot slip into gaps before a reservation; an 8–9 h limit often starts at once. Restore the long limit afterwards.
- **`skip_types` matches substrings** ("L4" also skips L40); use `=L4` for an exact type. The per-type retry cooldown lives in memory and is cleared by a daemon restart.
- **Exclusive vs shared trainings.** A non-exclusive training also attracts every later eval to its GPU (once dropped to 1/3 speed). Make it non-exclusive only to start early, then set it back.
- **Check that a request is current before acting.** Cross-session messages (especially via a remote bridge) can arrive a day late. Ask for a timestamp, check the referenced jobs/files are still pending, and scope queue-DB edits by job id, never by tag alone (tags repeat across days).
- **Never `scancel` an allocation by its raw job id.** Use `fwd alloc release NAME`, which refuses while a job runs there. A pending request can start in the seconds between your check and your cancel; this killed a resumed training once.
- **Some nodes are broken for us:** a GPU busy with someone else despite Slurm assigning it, or steps rejected ("Invalid node name"). Release that allocation and add the node to `acquire.exclude_nodes`.
- **Leaky device cgroups.** Some nodes show other jobs' GPUs to your steps. The probe keeps only the GPUs Slurm assigned: `scontrol show job -d` IDX = device minor, matched to the visible GPU through its PCI bus. Without this, jobs land on someone else's GPU.
- **Restart the daemon carefully.** `fwd daemon stop`, then wait until `fwd daemon status` says not running AND no `dispatch.daemon` process is left, then `fwd daemon start`.
  - Two daemons at once launch duplicates.
  - Launch files are tagged per launch, so a retried job never inherits an old exit code.
- **Acquisition counts only jobs that could run now.** A job waiting on `after_file` is not demand.
- **Slack stays quiet.** One concise summary per milestone (batch submitted or complete, final failure, allocation lost; 15-min window): changes, pace/ETA, every GPU held and what it runs, bottom line. No timer digests, never per event.
- **NFS negative caching.** A file written on another node can look missing for a long time after you looked it up once. The daemon trusts `srun`'s return code, uses per-attempt exit files, and lists the directory before reading.
- **`srun --overlap` GPU visibility.**
  - An overlap step sees the allocation's GPUs only when no other non-overlap step holds them. A 2-GPU non-overlap step blocks overlap access to them.
  - On some clusters overlap steps see only the first GPU.
  - Always read the visible GPU list from `fwd gpus`.
- **`srun` killed with SIGKILL leaves the step running.** The daemon scancels the step id recorded by `run_job.sh`, so a requeue never duplicates work.
- **Replacing a list file other workers are reading** gives "Stale file handle". The queue is SQLite (WAL), so this can't happen.
- **Several ad-hoc launchers on the same GPUs** cause OOM collisions, duplicate work and stale locks. That is why everything goes through one queue.
- **Shared GPUs:** placement is by measured free memory, plus the declared memory of jobs started in the last 5 minutes, plus a 3 GiB margin. Over-packing then shows up as OOM and is retried, never silently.
