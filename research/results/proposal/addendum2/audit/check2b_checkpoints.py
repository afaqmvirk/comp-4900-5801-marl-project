"""Check 2b: best.pt and last.pt hold the weights behind their validation rows.

Re-runs each run's validation (48 val64 maps, the trainer's val_seed 1729, the arm's horizon, one 48-lane batch as in
training) with this audit's own loop over the repo's simulator/policy, and compares every mean metric with the
validation.csv row at best.pt's step (and at the final step for last.pt).
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import A2, DER, PROTO, ROOT, Log  # noqa: E402

METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction", "seen",
           "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage")


def revalidate(job):
    arm, seed, which = job
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    from lunar.advised import AdvisedEnv, load
    from lunar.evaluate import uniforms_for
    cfg = json.loads((A2 / "runs" / arm / str(seed) / "run.json").read_text())["config"]
    val = np.load(ROOT / cfg["val_pool"])["maps"]
    policy, meta = load(A2 / "runs" / arm / str(seed) / which)
    H, ids = cfg["horizon"], list(range(len(val)))
    t0 = time.process_time()
    with AdvisedEnv(len(val), horizon=H, team_size=3, peer=True, auto_send=False, blackout=False) as env:
        env.reset(val)
        draws = uniforms_for(cfg["val_seed"], ids, H, 3)
        for t in range(H):
            local, mask = env.local()
            _, done = env.step(policy.act(local, mask, uniforms=draws[t]))
            if done.all():
                break
        final = env.metrics()
    means = {k: float(np.mean([float(v) for v in final[k]])) for k in METRICS}
    return arm, seed, which, meta["steps"], means, time.process_time() - t0


if __name__ == "__main__":
    log = Log("check2b_checkpoints")
    jobs = [(arm, seed, w) for arm in PROTO["arms"] for seed in DER["seeds"][arm] for w in ("best.pt", "last.pt")]
    with ProcessPoolExecutor(12) as pool:
        out = list(pool.map(revalidate, jobs))
    cpu = 0.0
    for arm, seed, which, step, means, secs in out:
        cpu += secs
        with (A2 / "runs" / arm / str(seed) / "validation.csv").open(newline="") as f:
            row = next(r for r in csv.DictReader(f) if int(r["steps"]) == step)
        stored = {("steps" if k == "episode_steps" else k): float(v) for k, v in row.items() if k != "steps"}
        diff = {k: (means[k], stored[k]) for k in METRICS if means[k] != stored[k]}
        log.check(not diff, f"{arm}/{seed} {which}: re-validation at step {step:,} reproduces validation.csv "
                            f"(area {100 * means['coverage_auc']:.4f}%)", json.dumps(diff))
    log(f"\nCPU {cpu / 60:.1f} min")
    log.save()
