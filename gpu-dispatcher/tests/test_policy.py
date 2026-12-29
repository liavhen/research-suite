"""Policy tests on a simulated cluster (no Slurm needed): python3 -m unittest discover -s tests -v

Slurm commands (squeue/sinfo/sbatch/scancel) and job launches are mocked; the queue lives in a temp FWD_HOME.
"""
import importlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Cluster:
    """Fake Slurm: free GPUs per (partition, type), submitted jobs, pending reasons."""

    def __init__(self):
        self.free = {("fast", "H200"): 0, ("public", "PRO6000"): 3, ("public", "L40"): 5}
        self.submitted, self.cancelled, self.reason, self.next_id = [], [], {}, 1000
        self.running, self.down, self.calls, self.sinfo = [], False, [], 0

    def sh(self, cmd, timeout=60):
        if cmd.startswith("sinfo"):
            self.sinfo += 1
            lines = [f"{p} gpu:{t}:8 gpu:{t}:{8 - n}(IDX:0) mixed" for (p, t), n in self.free.items()]
            return 0, "\n".join(lines), ""
        if cmd.startswith("sbatch"):
            self.next_id += 1
            self.submitted.append(cmd)
            return 0, f"{self.next_id}\n", ""
        self.calls.append(cmd.split()[0])
        if cmd.startswith("squeue --me"):
            if self.down:
                return 1, "", "Unable to contact slurm controller"
            ids = [str(1001 + i) for i in range(len(self.submitted))]
            rows = [f"{i}|PENDING|1:00||8|{self.reason.get(i, 'Resources')}" for i in ids if i not in self.cancelled]
            return 0, "\n".join(rows + [f"{i}|RUNNING|UNLIMITED|n1|8|None" for i in self.running]), ""
        if cmd.startswith("srun"):
            return 0, "0, GPU, 1024, 98304, 0, 00000000:01:00.0\n@@MINOR", ""
        if cmd.startswith("scancel"):
            self.cancelled.append(cmd.split()[1])
            return 0, "", ""
        return 0, "", ""


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["FWD_HOME"] = self.tmp.name
        import dispatch.core
        import dispatch.acquire
        import dispatch.daemon
        self.core = importlib.reload(dispatch.core)
        self.acq = importlib.reload(dispatch.acquire)
        self.dae = importlib.reload(dispatch.daemon)
        self.cl = Cluster()
        self.core.sh = self.acq.sh = self.dae.sh = self.cl.sh
        self.core.SNAP_TTL = 0.0
        self.launched = []

        def fake_launch(con, j, a, gpu):
            self.launched.append((j["name"], a["name"], gpu))
            con.execute("UPDATE jobs SET status='running', alloc=?, gpu=?, started=?, launch_tag=? WHERE id=?",
                        (a["name"], gpu, time.time(), str(time.time()), j["id"]))
            return None
        self.dae.launch = fake_launch
        Path(self.tmp.name, "config.json").write_text(json.dumps({"acquire": {
            "enabled": True, "trigger": "backlog", "partitions": [{"name": "fast"}, {"name": "public"}],
            "max_auto_allocs": 3, "backlog_min": 10, "overflow": True, "overflow_min": 30,
            "overflow_jobs": 5}}))
        self.con = self.core.db()

    def tearDown(self):
        self.tmp.cleanup()

    # helpers
    def alloc(self, name, gpus=1, total=96.0, auto=0):
        probe = [dict(index=i, name="GPU", used=0.0, total=total, util=0.0) for i in range(gpus)]
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, state, "
                         "time_left_min, auto) VALUES (?,?,?,1,2,'overlap',?,'RUNNING',1e9,?)",
                         (name, "9" + name[-1], "PRO6000", json.dumps(probe), auto))

    def job(self, name, age_min=0, exclusive=0, gpu_mem=20, status="queued", wait_file=None):
        cur = self.con.execute("INSERT INTO jobs (name, cwd, cmd, kind, gpu_mem, exclusive, status, created, deps, "
                               "wait_file) VALUES (?, '/tmp', 'true', 'gpu', ?, ?, ?, ?, '[]', ?)",
                               (name, gpu_mem, exclusive, status, time.time() - age_min * 60, wait_file))
        return cur.lastrowid

    def allocs(self):
        return {a["name"]: dict(a) for a in self.con.execute("SELECT * FROM allocs")}

    # tests: interrupted jobs
    def sample(self, rows=0, part_age=None, status="queued", started=None):
        """A sampling job with an output rule; optionally its npz (rows) and progress file already on disk."""
        import numpy as np
        d = Path(self.tmp.name, "s"); d.mkdir(exist_ok=True)
        cfg = json.loads(Path(self.tmp.name, "config.json").read_text())
        cfg["outputs"] = [{"cmd": r"sample .*-n (?P<n>\d+)(?:.* --seed (?P<seed>\d+))?.*--tag (?P<tag>\S+)", "file":
                           "s/{tag}-n{n}-seed{seed}.npz", "rows": "{n}", "defaults": {"seed": "0"}, "live": ".part*"}]
        Path(self.tmp.name, "config.json").write_text(json.dumps(cfg))
        if rows:
            np.savez(d / "x-n100-seed0.npz", np.zeros((rows, 2, 2, 3), "uint8"))
        if part_age is not None:
            (d / "x-n100-seed0.npz.part0of1.npz").write_text("p")
            os.utime(d / "x-n100-seed0.npz.part0of1.npz", (time.time() - part_age,) * 2)
        jid = self.job("x:sample", status=status)
        self.con.execute("UPDATE jobs SET cwd=?, cmd='sample -n 100 --tag x', alloc='a1', gpu=0, launch_tag='t', "
                         "started=? WHERE id=?", (self.tmp.name, started, jid))
        self.dae.PROCS.clear(); self.dae.LOST.clear()
        return jid

    def ended(self, jid, srun_rc, exit_file=None):
        class P:
            def poll(self):
                return srun_rc
        self.dae.PROCS[jid] = P()
        f = self.core.attempt_files(dict(id=jid, launch_tag="t"))[0]
        f.parent.mkdir(parents=True, exist_ok=True)
        if exit_file is not None:
            f.write_text(f"{exit_file} 1 n1")
        self.dae.reconcile(self.con, self.allocs())                    # starts the 60 s grace period, if any
        if jid in self.dae.LOST:
            self.dae.LOST[jid] -= 61
            self.dae.reconcile(self.con, self.allocs())
        return self.con.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()[0]

    def test_srun_exit_0_without_exit_file_is_an_interruption(self):
        self.assertEqual(self.ended(self.sample(status="running", started=1), 0), "queued")      # 27 Dec: was "done"

    def test_finished_sample_is_done(self):
        self.assertEqual(self.ended(self.sample(rows=100, status="running", started=1), 0, 0), "done")

    def test_exit_0_with_too_few_images_is_retried_then_fails(self):
        jid = self.sample(rows=64, status="running", started=1)
        self.assertEqual(self.ended(jid, 0, 0), "queued")
        self.con.execute("UPDATE jobs SET status='running', attempts=max_attempts-1 WHERE id=?", (jid,))
        self.dae.LOST.clear()
        self.assertEqual(self.ended(jid, 0, 0), "failed")

    def test_job_without_output_rule_still_finishes(self):
        jid = self.job("plain", status="running")
        self.con.execute("UPDATE jobs SET launch_tag='t', alloc='a1' WHERE id=?", (jid,))
        self.assertEqual(self.ended(jid, 0, 0), "done")

    def test_no_second_copy_while_the_old_one_still_saves(self):
        self.alloc("a1")
        jid = self.sample(part_age=300, started=1)
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [])
        os.utime(Path(self.tmp.name, "s", "x-n100-seed0.npz.part0of1.npz"), (time.time() - 2000,) * 2)
        self.dae.schedule(self.con, self.allocs())                     # stopped saving: resume it
        self.assertEqual(len(self.launched), 1)

    def test_sample_finished_by_its_lost_copy_is_not_rerun(self):
        self.alloc("a1")
        jid = self.sample(rows=100, started=1)
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [])
        self.assertEqual(self.con.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()[0], "done")

    # tests: load on the Slurm controller
    def test_one_squeue_serves_all_allocations(self):
        self.core.SNAP_TTL = 100.0
        for n in "123":
            self.alloc("a" + n)
        self.cl.running = ["91", "92", "93"]
        for a in self.allocs().values():
            self.core.probe_alloc(self.con, a, deep=False)
        self.assertEqual(self.cl.calls, ["squeue"])                    # and no srun/scontrol for a shallow probe
        self.assertEqual({a["state"] for a in self.allocs().values()}, {"RUNNING"})
        self.assertTrue(all(json.loads(a["probe"]) for a in self.allocs().values()))    # GPUs still known

    def test_unreachable_controller_does_not_lose_allocations(self):
        self.alloc("a1")
        self.cl.down = True
        self.core.probe_alloc(self.con, self.allocs()["a1"])
        self.assertEqual(self.allocs()["a1"]["state"], "RUNNING")
        self.cl.down = False                                           # answers again, and the job is not there
        self.core.probe_alloc(self.con, self.allocs()["a1"])
        self.assertEqual(self.allocs()["a1"]["state"], "GONE")

    def test_finished_job_marks_its_allocation_for_a_fresh_probe(self):
        self.alloc("a1")
        jid = self.job("s1", status="running")
        self.con.execute("UPDATE jobs SET alloc='a1', launch_tag='t', host='elsewhere' WHERE id=?", (jid,))
        self.core.attempt_files(dict(id=jid, launch_tag="t"))[0].parent.mkdir(parents=True, exist_ok=True)
        self.core.attempt_files(dict(id=jid, launch_tag="t"))[0].write_text("0 1 n1")
        self.dae.reconcile(self.con, self.allocs())
        self.assertEqual(self.dae.DIRTY, {"a1"})

    def test_acquisition_attempts_are_throttled(self):
        self.job("eval1", age_min=15)
        self.cl.free = {}
        for _ in range(5):
            self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertEqual(self.cl.sinfo, 1)

    # tests
    def test_backlog_triggers_acquisition_of_best_free_type(self):
        self.job("eval1", age_min=15)
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertEqual(len(self.cl.submitted), 1)
        self.assertIn("gpu:PRO6000:1", self.cl.submitted[0])           # H200 has 0 free -> next best: PRO6000
        self.assertIn("-p public", self.cl.submitted[0])

    def test_no_backlog_no_acquisition(self):
        self.job("eval1", age_min=2)
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertEqual(self.cl.submitted, [])

    def test_job_waiting_on_missing_file_is_not_demand(self):
        self.job("eval1", age_min=60, wait_file=os.path.join(self.tmp.name, "ckpt_not_yet.pt"))
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertEqual(self.cl.submitted, [])

    def test_user_limit_cancels_and_skips_partition(self):
        self.job("eval1", age_min=15)
        self.acq.maybe_acquire(self.con, last_loss=0)
        jid = self.cl.submitted[0].split()[0] and str(self.cl.next_id)
        self.cl.reason[jid] = "QOSMaxGRESPerUser"
        self.acq.maybe_acquire(self.con, last_loss=0)                    # sees the limit: cancel + block public
        self.assertIn(jid, self.cl.cancelled)
        self.assertNotIn(f"auto-PRO6000-{jid}", self.allocs())
        n = len(self.cl.submitted)
        self.acq.maybe_acquire(self.con, last_loss=0)                    # public blocked, fast has nothing free
        self.assertEqual(len(self.cl.submitted), n)

    def test_overflow_places_exactly_one_guest_beside_training(self):
        self.alloc("pro_a", gpus=1)
        t = self.job("train", exclusive=1, gpu_mem=40, status="running")
        self.con.execute("UPDATE jobs SET alloc='pro_a', gpu=0, started=? WHERE id=?", (time.time() - 3600, t))
        for i in range(6):
            self.job(f"eval{i}", age_min=45)
        self.acq.ACQ["none_found"] = time.time()                          # nothing could be acquired
        allocs = self.allocs()
        self.dae.schedule(self.con, allocs)
        self.assertEqual([l[0] for l in self.launched], ["eval0"])       # one guest only
        self.dae.schedule(self.con, allocs)
        self.assertEqual(len(self.launched), 1)

    def test_no_overflow_while_capacity_can_be_acquired(self):
        self.alloc("pro_a", gpus=1)
        t = self.job("train", exclusive=1, gpu_mem=40, status="running")
        self.con.execute("UPDATE jobs SET alloc='pro_a', gpu=0, started=? WHERE id=?", (time.time() - 3600, t))
        for i in range(6):
            self.job(f"eval{i}", age_min=45)
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [])                               # trainings stay alone

    def test_no_overflow_while_a_request_is_pending(self):
        self.alloc("pro_a", gpus=1)
        t = self.job("train", exclusive=1, gpu_mem=40, status="running")
        self.con.execute("UPDATE jobs SET alloc='pro_a', gpu=0, started=? WHERE id=?", (time.time() - 3600, t))
        for i in range(6):
            self.job(f"eval{i}", age_min=45)
        self.acq.ACQ["none_found"] = time.time()
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, auto, state) "
                         "VALUES ('auto-L40-1', '1', 'L40', 1, 1, 'PENDING')")
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [])

    def test_pool_gpu_preferred_over_guest_slot_even_in_overflow(self):
        self.alloc("pro_a", gpus=1, total=96.0)
        self.alloc("evalbox", gpus=1, total=48.0, auto=1)
        t = self.job("train", exclusive=1, gpu_mem=40, status="running")
        self.con.execute("UPDATE jobs SET alloc='pro_a', gpu=0, started=? WHERE id=?", (time.time() - 3600, t))
        for i in range(6):
            self.job(f"eval{i}", age_min=45)
        self.acq.ACQ["none_found"] = time.time()                          # overflow active
        self.dae.schedule(self.con, self.allocs())
        first_two = self.launched[:2]
        self.assertEqual([l[1] for l in first_two], ["evalbox", "evalbox"])   # pool filled first (cap 2)
        self.assertIn(("eval2", "pro_a", 0), self.launched)                # then exactly one guest
        self.assertEqual(len(self.launched), 3)

    def test_preempted_auto_alloc_is_released_as_lost_capacity(self):
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, auto, state, ran, created) "
                         "VALUES ('auto-H200-5', '5', 'H200', 1, 1, 'PENDING', 1, ?)", (time.time(),))
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertIn("5", self.cl.cancelled)
        self.assertNotIn("auto-H200-5", self.allocs())
        self.assertGreater(self.core.last_loss(), time.time() - 60)

    def test_partition_block_clears_when_our_capacity_there_is_lost(self):
        self.acq.block_partition("public")
        self.job("eval1", age_min=15)
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertEqual(self.cl.submitted, [])                          # blocked
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, auto, state, ran, created, partition) "
                         "VALUES ('auto-X-6', '6', 'PRO6000', 1, 1, 'PENDING', 1, ?, 'public')", (time.time(),))
        self.acq.maybe_acquire(self.con, last_loss=0)                    # preempted alloc released -> unblock
        self.acq.maybe_acquire(self.con, last_loss=0)
        self.assertTrue(any("-p public" in c for c in self.cl.submitted))

    def test_waiting_training_drains_an_eval_gpu_in_a_quota_blocked_partition(self):
        self.cl.free = {("public", "H200"): 2}
        self.acq.block_partition("public")
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, auto, state, ran, created, partition, "
                         "probe, max_jobs_per_gpu, mode) VALUES ('auto-L40-7', '7', 'L40', 1, 1, 'RUNNING', 1, ?, "
                         "'public', '[]', 2, 'overlap')", (time.time(),))
        self.job("training", age_min=5, exclusive=1, gpu_mem=50)
        self.acq.maybe_acquire(self.con, last_loss=time.time())
        a = self.allocs()["auto-L40-7"]
        self.assertEqual((a["enabled"], a["drain"]), (0, 1))                # drained, not killed
        self.acq.maybe_release(self.con)                                    # empty -> released, quota back
        self.assertIn("7", self.cl.cancelled)
        self.acq.maybe_acquire(self.con, last_loss=time.time())
        self.assertTrue(any("gpu:H200:1" in x and "-p public" in x for x in self.cl.submitted))

    def test_eval_prefers_faster_gpu_type_in_pool(self):
        for name, typ, total in (("slow", "L40", 48.0), ("fast", "PRO6000", 96.0)):
            probe = [dict(index=0, name=typ, used=0.0, total=total, util=0.0)]
            self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, "
                             "state, time_left_min, auto) VALUES (?,?,?,1,4,'overlap',?,'RUNNING',1e9,1)",
                             (name, name, typ, json.dumps(probe)))
        self.job("eval0", age_min=1)
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched[0][1], "fast")

    def test_strict_tiers_reserve_gpu_for_waiting_exclusive_job(self):
        probe = [dict(index=0, name="H200", used=10.0, total=140.0, util=50.0)]
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, state, "
                         "time_left_min, auto) VALUES ('h', 'h', 'H200', 1, 4, 'overlap', ?, 'RUNNING', 1e9, 1)",
                         (json.dumps(probe),))
        t1 = self.job("tier1_eval_running", status="running")
        self.con.execute("UPDATE jobs SET alloc='h', gpu=0, started=?, priority=105 WHERE id=?", (time.time() - 600, t1))
        q1 = self.job("tier1_eval_queued", age_min=1)
        tr = self.job("train_h200", age_min=1, exclusive=1, gpu_mem=50)
        lo = self.job("tier3_eval", age_min=1)
        self.con.execute("UPDATE jobs SET priority=105 WHERE id=?", (q1,))
        self.con.execute("UPDATE jobs SET priority=100, gpu_type='H200' WHERE id=?", (tr,))
        self.con.execute("UPDATE jobs SET priority=85 WHERE id=?", (lo,))
        self.dae.schedule(self.con, self.allocs())
        names = [l[0] for l in self.launched]
        self.assertIn("tier1_eval_queued", names)        # higher tier still uses the GPU
        self.assertNotIn("tier3_eval", names)            # lower tier may not refill it
        self.assertNotIn("train_h200", names)            # GPU not empty yet

    def test_freed_gpu_goes_to_training_while_higher_priority_eval_uses_pool(self):
        for name, typ, total in (("freed", "PRO6000", 96.0), ("pool", "L40", 48.0)):
            probe = [dict(index=0, name=typ, used=0.0, total=total, util=0.0)]
            self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, "
                             "state, time_left_min, auto) VALUES (?,?,?,1,4,'overlap',?,'RUNNING',1e9,0)",
                             (name, name, typ, json.dumps(probe)))
        ev = self.job("eval_12step", age_min=1)
        tr = self.job("noise_train", age_min=1, exclusive=1, gpu_mem=50)
        self.con.execute("UPDATE jobs SET priority=105 WHERE id=?", (ev,))
        self.con.execute("UPDATE jobs SET priority=104, gpu_type='PRO6000' WHERE id=?", (tr,))
        self.dae.schedule(self.con, self.allocs())
        self.assertIn(("eval_12step", "pool", 0), self.launched)
        self.assertIn(("noise_train", "freed", 0), self.launched)

    def test_running_job_seen_by_probe_is_not_double_counted(self):
        probe = [dict(index=0, name="PRO6000", used=30.0, total=96.0, util=90.0)]
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, state, "
                         "time_left_min, auto, probed) VALUES ('g', 'g', 'PRO6000', 1, 8, 'overlap', ?, 'RUNNING', "
                         "1e9, 1, ?)", (json.dumps(probe), time.time()))
        r = self.job("running_eval", status="running", gpu_mem=30)
        self.con.execute("UPDATE jobs SET alloc='g', gpu=0, started=? WHERE id=?", (time.time() - 120, r))
        v = self.dae.gpu_view(self.con, self.allocs())[("g", 0)]
        self.assertEqual(v["used"], 30.0)                     # probe already includes it

    def test_reserve_flag_stops_small_jobs_starving_a_big_urgent_one(self):
        probe = [dict(index=0, name="H200", used=120.0, total=140.0, util=100.0)]
        self.con.execute("INSERT INTO allocs (name, jobid, gpu_type, enabled, max_jobs_per_gpu, mode, probe, state, "
                         "time_left_min, auto) VALUES ('h', 'h', 'H200', 1, 8, 'overlap', ?, 'RUNNING', 1e9, 1)",
                         (json.dumps(probe),))
        big = self.job("urgent_sample", age_min=1, gpu_mem=24)
        small = self.job("small_dino", age_min=1, gpu_mem=10)
        self.con.execute("UPDATE jobs SET priority=110, reserve=1, gpu_type='H200' WHERE id=?", (big,))
        self.con.execute("UPDATE jobs SET priority=83 WHERE id=?", (small,))
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [])                 # 17 GiB free: the small job may NOT take it

    def test_evals_go_to_free_pool_gpu_not_training_gpu(self):
        self.alloc("pro_a", gpus=1)
        self.alloc("evalbox", gpus=1, auto=1)
        t = self.job("train", exclusive=1, gpu_mem=40, status="running")
        self.con.execute("UPDATE jobs SET alloc='pro_a', gpu=0, started=? WHERE id=?", (time.time() - 3600, t))
        self.job("eval0", age_min=1)
        self.dae.schedule(self.con, self.allocs())
        self.assertEqual(self.launched, [("eval0", "evalbox", 0)])

    def test_launch_tags_are_unique_per_launch(self):
        j = dict(id=7, attempts=0, preemptions=0, launch_tag=None)
        a = self.core.attempt_files(j, "111")[0]
        b = self.core.attempt_files(j, "222")[0]
        self.assertNotEqual(a, b)


    def test_retry_unblocks_jobs_blocked_by_its_failure(self):
        a = self.job("sample", status="cancelled")
        b = self.job("dino")
        self.con.execute("UPDATE jobs SET deps=? WHERE id=?", (json.dumps([a]), b))
        self.dae.block_orphans(self.con)
        self.assertEqual(self.con.execute("SELECT status FROM jobs WHERE id=?", (b,)).fetchone()[0], "blocked")
        self.con.commit()
        import dispatch.__main__ as cli
        cli = importlib.reload(cli)
        argv = sys.argv
        sys.argv = ["fwd", "retry", str(a)]
        try:
            cli.main()
        finally:
            sys.argv = argv
        con = self.core.db()
        self.assertEqual(con.execute("SELECT status FROM jobs WHERE id=?", (a,)).fetchone()[0], "queued")
        self.assertEqual(con.execute("SELECT status FROM jobs WHERE id=?", (b,)).fetchone()[0], "queued")


    def test_idle_auto_alloc_kept_while_evals_wait_on_a_running_training(self):
        self.alloc("auto-a", auto=1)
        self.con.execute("UPDATE allocs SET idle_since=? WHERE name='auto-a'", (time.time() - 3600,))
        trainer = self.job("train", status="running")
        ev = self.job("eval", wait_file=os.path.join(self.tmp.name, "ckpt_later.pt"))
        self.con.execute("UPDATE jobs SET producer=? WHERE id=?", (trainer, ev))
        self.acq.maybe_release(self.con)
        self.assertIn("auto-a", self.allocs())                       # evals are coming: keep the GPU
        self.con.execute("UPDATE jobs SET status='done' WHERE id=?", (trainer,))
        self.con.execute("UPDATE jobs SET status='done' WHERE id=?", (ev,))
        self.con.execute("UPDATE allocs SET idle_since=? WHERE name='auto-a'", (time.time() - 3600,))
        self.acq.maybe_release(self.con)
        self.assertNotIn("auto-a", self.allocs())                    # nothing left: released


if __name__ == "__main__":
    unittest.main()
