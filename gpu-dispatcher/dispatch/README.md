# fwdispatch: one queue for every GPU/CPU job

One Claude session (the **dispatcher session**, set up with the `gpu-dispatcher` skill) owns the queue and the GPUs. Other sessions ask it for runs, or submit
directly with `fwd submit`, and never launch `srun`/`sbatch` work on the shared allocations themselves.

```
requesting sessions ──SendMessage / fwd submit──▶ queue.db ◀── daemon (every 20 s: probe, reconcile, retry, place)
                                                     │                     │ srun --overlap steps in held allocations
                    dispatcher session    ◀── events.log (Monitor) ──────┘ + Slack on failures / blocks / alloc loss
```

- **Code:** `dispatch/` (Python 3.8+, stdlib only).
- **Launcher:** `~/.local/bin/fwd`, a symlink to `dispatch/fwd`. It works from any directory, and `--cwd` defaults to the caller's directory.
- **State:** `$FWD_HOME` (default `~/.fwdispatch`): `queue.db`, `logs/<id>.log`, `events.log`, `daemon.log`, and `config.json` (`{"slack_webhook": ...}`). It lives outside every worktree.

## For requesting sessions
Send the dispatcher session a message, or run `fwd submit` yourself. Give, per job:

| field | meaning | default |
|---|---|---|
| `name`, `cmd`, `cwd` | what to run, and where. The command must **resume from its own checkpoint** when re-run, because preempted jobs are re-run | cwd = caller's directory |
| `gpu_mem` | GiB needed on **one** GPU (peak). Measure it; the scheduler places by free memory | 20 |
| `exclusive` | alone on its GPU (trainings, timing runs) | false |
| `gpu_type` | `H200` / `PRO6000` if it matters | any |
| `cpu` | CPU-only job (e.g. the ADM evaluator) | false |
| `est_min` | expected runtime; the job is not placed on an allocation with less time left | none |
| `after` | job ids, or `@name` of an earlier job in the same spec file | [] |
| `batch_ladder` | e.g. `[64, 32, 16]`, substituted for `{batch}` in `cmd`; each OOM steps down one rung | none |
| `priority`, `max_attempts`, `stall_min`, `notify_done`, `tag`, `requester`, `env` | | 0, 3, 30, false |

**Spec-only keys (for large grids).**
- `"group": "train"`: at most one job of the group per GPU. Use it so non-exclusive trainings never share a GPU.
- `"token": "npz", "token_limit": 10, "token_release": "@<chain's last job>"`: at most 10 started holders whose release job has not ended. Use it to cap sample files on disk until they are scored. `token_release` may point forward in the spec.
- Every job gets its own `MASTER_PORT` / `PET_MASTER_PORT`, so several `torchrun` jobs on one node don't collide.

**Splitting into stages.** Split work into GPU stages and CPU stages linked by `after`, so a GPU never waits on a
CPU phase. Example: sample (GPU) → ADM FID (CPU) → DINOv2 (short GPU).

```bash
fwd submit --name c3_dit4_feat_lora --cmd 'torchrun --nproc_per_node=1 -m scripts.train_cond ...' \
           --gpu-mem 45 --exclusive --est-min 300 --tag cond3 --requester coding --notify-done
fwd submit --spec jobs.json          # many jobs + dependencies at once
fwd status [--tag cond3]  |  fwd show ID  |  fwd log ID  |  fwd cancel ID  |  fwd events
```

## On-node verification (`fwd inspect`; also automatic every 15 min)
For every GPU of every running allocation, this reads nvidia-smi and the process environment on the node itself, then matches each GPU process to its job by `FWD_JOB_ID` and `FWD_LAUNCH_TAG`. For each job it parses step, it/s and loss from the log tail, and compares progress with the previous inspection.

Flags:
- `missing`: a running job with no process on its GPU.
- `duplicate` / `orphan`: a stray copy of our job. Its step is scancelled.
- `foreign`: a non-fwd process on our GPU. Reported only.
- `idle`: under 5% utilization twice in a row.
- `stuck`: 100% utilization with under 1 GiB used.
- `no-progress`: the step did not advance in 8 min or more.
- `nan`: the loss is NaN or inf.

Anomalies become `anomaly` events, sent to Slack as a batched urgent alert. Supervisors run `fwd inspect` within minutes of every placement, and report a per-GPU table.

Only GPUs Slurm assigned to the allocation are used or inspected (GRES IDX ↔ device minor via the PCI bus), because some nodes expose other jobs' GPUs to your steps.

## Failure playbook (automatic)
| class | detected by (last attempt's log tail / exit) | action |
|---|---|---|
| preempted | step cancelled, "DUE TO PREEMPTION/TIME LIMIT", the allocation is gone, or the step vanished with no exit code | requeue, not charged as an attempt (gives up after 10 preemptions) |
| oom | CUDA out of memory | next `batch_ladder` rung AND `gpu_mem` ×1.5 (on shared GPUs an OOM is usually the neighbours, so it must land where there is real headroom); requeue |
| transient | Stale file handle, No CUDA GPUs, NCCL, I/O, EOFError, … | requeue (charged) |
| killed | `Killed` / host OOM-kill | requeue (charged) |
| code | a Python exception not listed above | **failed, no retry**: the supervisor reads the log and tells the requester |
| unknown | anything else | requeue (charged) |

- A job fails for good after `max_attempts` charged attempts.
- Jobs that depend on a failed or cancelled job become `blocked`; `fwd release ID` re-queues them.
- A running job whose log is silent for `stall_min` raises a `stall` event; nothing is killed automatically.
- **Slack: one executive summary per burst of activity** (`dispatch/digest.py`), never per event, never on a timer:
  - **Trigger (milestones only):** a batch submitted, a whole tag complete, a final failure, an allocation lost/started, a daemon error. Single job starts/ends and deliberate releases never trigger. The first event opens a
    `window_min` (15) window; everything in it goes into ONE message.
  - **Message:** headline (GPUs held · busy · idle), what changed per tag (submitted / started / finished, with
    run time, pace and ETA; failures in plain English), holdings (every allocation and GPU and what it runs, idle
    flagged), and a bottom line (e.g. idle GPUs while jobs wait = over-asking or a placement problem).
  - Configure via `config.json` `"slack": {"window_min": 15}`.

## For the supervising session
1. Keep the daemon up: `fwd daemon status`; if it's dead, `fwd daemon start`.
2. Watch the events: `Monitor` on `tail -F ~/.fwdispatch/events.log | grep --line-buffered -E '"kind": "(failed|blocked|stall|alloc|daemon-error|retry|preempted)"'`, re-armed on expiry.
3. On `failed` (class `code`): read `fwd log ID`, diagnose, and message the requester. Never edit their code.
4. On `stall`: check `fwd gpus` and the log. Kill only with `fwd cancel ID`, and tell the requester.
5. On a request: turn it into jobs (measure `gpu_mem` once if unknown), set dependencies and priorities, and reply with the job ids and an ETA.
6. Optimality:
   - Trainings get `exclusive` and the fastest free GPU (measure it/s per GPU type once; e.g. H200 ≈ 1.55× an RTX PRO 6000 for a DiT-XL fine-tune).
   - Evals pack onto shared GPUs by memory.
   - CPU-bound stages run as `cpu` jobs.
   - Nothing should sit queued while a GPU has room; if one does, check its `gpu_type` and `est_min` constraints.
7. Allocations:
   - Register each held allocation with `fwd alloc add NAME JOBID --gpu-type T`.
   - When an allocation ends, its jobs requeue automatically onto the remaining ones.
   - Disable an allocation before giving it back: `fwd alloc disable NAME`.

## Placement policy (default)
Trainings run `exclusive`, on the fastest GPUs. Evals launch once their checkpoint exists, on an elastic eval pool:
- free held GPUs and auto-acquired GPUs;
- the pool grows when ready jobs wait more than `backlog_min`, and shrinks after `idle_release_min` idle.

Only if the backlog is large and nothing can be acquired does one guest run beside a training (`overflow`). See SKILL.md §2. Tests: `python3 -m unittest discover -s tests -v` (simulated cluster).

## Capacity acquisition (optional; `"acquire"` in config.json)
- **Trigger:** after a preemption or a lost allocation, while ready GPU jobs can't be placed.
- **Request:** 1 GPU of the best free type that fits a waiting job (its `gpu_type` and `gpu_mem`).
  - Order: your `gpu_priority`, then the rest by speed.
  - Partitions are tried in the configured order, using `sbatch --wrap 'sleep infinity'` (job name `fwd-auto`).
- **Fallback:** a request still pending after `pending_timeout_min` is cancelled, and the next type is tried.
- **Release:** idle auto-acquired allocations are released after `idle_release_min`. Your own registered allocations are never cancelled.
- **Commands:** `fwd acquire` lists free GPUs by type; `--now` forces one request. `fwd alloc release NAME` releases an auto allocation.

## Security
- **Private state:** `FWD_HOME` is private (0700). Every queued command runs as you, so no other account may write to the queue.
- **No secrets in jobs:** never put credentials in `cmd` or `env`. They are stored in `queue.db`; env values are kept out of the logs.
- **The one credential:** the Slack webhook. It lives only in `config.json`, which is kept at mode 600.
- **No environment-specific values in the code:** hostnames, job ids, usernames and paths exist only in the local queue state.

## Safety
- The daemon only ever kills **its own** `srun` processes, by their process group.
- It never touches other users' jobs or Slurm jobs it didn't start.
- It never deletes files.
