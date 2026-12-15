"""EXAMPLE spec builder (adapt the three commands to your project).

Spec builder: trainings + per-checkpoint eval chains (sample GPU -> DINOv2 GPU -> ADM CPU, strictly sequential:
partial evals merge into one <npz>.eval.json). Prints a JSON spec for `fwd submit --spec`.

python3 dispatch/recipes/cond_grid.py --runs runs.json --ks 4000,8000 --steps 8,12,24 --s 0,1 > spec.json
  runs.json: [{"name": "c3_dit4_feat_lora", "train_cmd": "...", "gpu_mem": 45, "est_min": 330,
               "s": [0, 1]  (optional per-run override, e.g. [1] for receivers without an s knob)}, ...]
Order inside the spec: every training first; per run, eval chains for the earliest checkpoint and most-wanted
(steps, s) first (12-step cells before 8 and 24), so priorities follow what the user reads first.
"""
import argparse
import json
from pathlib import Path



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--ks", default=None, help="default: each run's own \"ckpts\" list")
    p.add_argument("--steps", default="12,8,24")
    p.add_argument("--s", default="0,1")
    p.add_argument("--cwd", required=True, help="project root the commands run in")
    p.add_argument("--python", default="python", help="interpreter for the commands")
    p.add_argument("--requester", default="requester")
    p.add_argument("--tag", default="cond3")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--train-priority", type=int, default=10)
    p.add_argument("--adm-gpu-type", default="", help="run the metric stage on this GPU type (default: CPU job)")
    p.add_argument("--adm-gpu-mem", type=float, default=8)
    a = p.parse_args()
    runs = json.load(open(a.runs))
    ks = [int(x) for x in a.ks.split(",")] if a.ks else None
    steps = [int(x) for x in a.steps.split(",")]
    spec = []
    for r in runs:
        spec.append(dict(name=r["name"], cmd=r.get("train_cmd") or r["cmd"], cwd=a.cwd, gpu_mem=r.get("gpu_mem", 45),
                         exclusive=r.get("exclusive", True),
                         est_min=r.get("est_min"), priority=a.train_priority, tag=a.tag, requester=a.requester,
                         notify_done=True, max_attempts=3, stall_min=30, gpu_type=r.get("gpu_type")))
    def run_ckpts(r):
        if ks:
            return [(k, f"storage/runs/{r['name']}/model{k:09d}.pt") for k in ks]
        return [(int(Path(c).stem.replace("model", "")), c) for c in r["ckpts"]]

    cells = sorted({(k, n, r["name"], s) for r in runs for k, _ in run_ckpts(r)
                    for n in r.get("nsteps", steps) for s in r.get("s", [int(x) for x in a.s.split(",")])},
                   key=lambda c: (c[0], steps.index(c[1]) if c[1] in steps else 99, c[2], c[3]))
    ckmap = {(r["name"], k): c for r in runs for k, c in run_ckpts(r)}
    for k, n, rname, s in cells:
        r = {"name": rname}
        tag = f"{rname}_k{k}_euler_steps{n}_s{s}"
        npz = f"storage/samples/{tag}-n{a.n}-seed0.npz"
        ck = ckmap[(rname, k)]
        prio = 5 if n == 12 else 3      # 12-step cells first
        spec += [
            dict(name=f"{tag}:sample", cwd=a.cwd, tag=a.tag, requester=a.requester, priority=prio,
                 after_file=ck, producer=f"@{r['name']}", gpu_mem=30, batch_ladder=[64, 32, 16],
                 cmd=f"{a.python} -m scripts.sample_external cond_sit --ckpt {ck} --solver euler --steps {n} "
                     f"--s {s} -n {a.n} --batch {{batch}} --tag {tag}"),
            dict(name=f"{tag}:dino", cwd=a.cwd, tag=a.tag, requester=a.requester, priority=prio,
                 after=[f"@{tag}:sample"], gpu_mem=10,
                 cmd=f"{a.python} -m scripts.evaluate {npz} --skip-inception"),
            dict(name=f"{tag}:adm", cwd=a.cwd, tag=a.tag, requester=a.requester, priority=prio,
                 after=[f"@{tag}:dino"],
                 **(dict(gpu_type=a.adm_gpu_type, gpu_mem=a.adm_gpu_mem, env={"FWA_ADM_GPU": "1"})
                    if a.adm_gpu_type else dict(cpu=True, cpus=8)),
                 cmd=f"{a.python} -m scripts.evaluate {npz} --skip-dino && rm -f {npz}"),
        ]
    print(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
