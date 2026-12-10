"""Check 3b: re-simulate test episodes with the repo's simulator, policy loader and per-map draw, using this audit's
own evaluation loop (not addendum2_study / proposal_train.evaluate), and compare every metric to the CSVs exactly.

Jobs (all single-threaded, run in parallel):
- all 20 learned runs on all 256 maps in the original 64-lane batches (L arms at 512 ticks, H arms at 1024);
- both hand rules on all 256 maps at 1024 ticks;
- batch-layout sensitivity: H-full on 32 random maps in one 32-lane batch, and 4 maps one lane at a time.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import A2, DER, PROTO, ROOT, Log, read_rows  # noqa: E402

METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction", "seen",
           "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage")
KW = dict(team_size=3, peer=True, auto_send=False, blackout=False)


def learned(arm, seed, horizon, groups):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    from lunar.advised import AdvisedEnv, load
    from lunar.evaluate import uniforms_for
    maps = np.load(A2 / "maps/std64.npz")["maps"]
    policy, meta = load(A2 / "runs" / arm / str(seed) / "best.pt")
    out, t0 = {}, time.process_time()
    for ids in groups:
        with AdvisedEnv(len(ids), horizon=horizon, **KW) as env:
            env.reset(maps[ids])
            draws = uniforms_for(DER["draw_seed"], ids, horizon, 3)
            for t in range(horizon):
                local, mask = env.local()
                _, done = env.step(policy.act(local, mask, uniforms=draws[t]))
                if done.all():
                    break
            final = env.metrics()
        for lane, m in enumerate(ids):
            out[int(m)] = {k: float(final[k][lane]) for k in METRICS}
    return out, time.process_time() - t0, meta["horizon"]


def hand(name, horizon, groups):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import json
    from lunar.env import BatchEnv
    from lunar.env_coord import CoordBatchEnv
    from lunar.hand_coord import params
    maps = np.load(A2 / "maps/std64.npz")["maps"]
    h = PROTO["hands"][name]
    out, t0 = {}, time.process_time()
    for ids in groups:
        if h["kind"] == "relay":
            with BatchEnv(len(ids), horizon=horizon, **KW) as env:
                env.reset(maps[ids])
                final = env.run_heuristic(int(h["q"]))
        else:
            prm = params(json.loads((ROOT / h["spec"]).read_text())["winner"])
            with CoordBatchEnv(len(ids), horizon=horizon, **KW) as env:
                env.reset(maps[ids])
                for _ in range(horizon):
                    _, done = env.step(env.coord(prm))
                    if done.all():
                        break
                final = env.metrics()
        for lane, m in enumerate(ids):
            out[int(m)] = {k: float(final[k][lane]) for k in METRICS}
    return out, time.process_time() - t0, horizon


def run(job):
    kind, *args = job
    return (learned if kind == "learned" else hand)(*args)


if __name__ == "__main__":
    log = Log("check3_resim")
    full = [list(range(s, s + 64)) for s in range(0, 256, 64)]
    rng = np.random.default_rng(20261205)
    subset = sorted(int(x) for x in rng.choice(256, 32, replace=False))
    singles = [[int(x)] for x in rng.choice(256, 4, replace=False)]
    picks = {"L-full": DER["seeds"]["L-full"][0], "L-shared": DER["seeds"]["L-shared"][-1],
             "H-full": DER["seeds"]["H-full"][0], "H-shared": DER["seeds"]["H-shared"][-1]}
    # re-simulation turned out to cost ~15 CPU-s per run, so every learned run is re-simulated on every map
    jobs = {f"{arm}-{seed} (original 64-lane batches)": ("learned", arm, seed,
                                                          int(PROTO["settings"][a["settings"][0]]["horizon"]), full)
            for arm, a in PROTO["arms"].items() for seed in DER["seeds"][arm]}
    jobs["hand-relay64 (original batches)"] = ("hand", "relay64", 1024, full)
    jobs["hand-best64 (original batches)"] = ("hand", "best64", 1024, full)
    jobs[f"H-full-{picks['H-full']} (32 random maps, one 32-lane batch)"] = ("learned", "H-full", picks["H-full"], 1024, [subset])
    jobs[f"H-full-{picks['H-full']} (4 maps, one lane each)"] = ("learned", "H-full", picks["H-full"], 1024, singles)
    t0 = time.time()
    with ProcessPoolExecutor(12) as pool:
        results = dict(zip(jobs, pool.map(run, jobs.values())))
    cpu = 0.0
    for label, (got, secs, hz) in results.items():
        cpu += secs
        kind, name = jobs[label][0], jobs[label][1]
        setting = "std64" if name.startswith("L-") else "std64long"
        fname = f"hand-{name}" if kind == "hand" else f"{name}-{jobs[label][2]}"
        ref = {int(r["map"]): {k: float(r[k]) for k in METRICS} for r in read_rows(A2 / "episodes" / setting / f"{fname}.csv")}
        diff_maps = [m for m in got if got[m] != ref[m]]
        worst = max((abs(got[m][k] - ref[m][k]) for m in diff_maps for k in METRICS), default=0.0)
        log.check(not diff_maps, f"{label}: {len(got)} maps at {hz} ticks re-simulated, every metric identical to "
                                 f"{setting}/{fname}.csv", f"{len(diff_maps)} maps differ, e.g. {diff_maps[:6]}, max abs diff {worst:.3g}")
        log(f"    cpu {secs:.0f} s; mean coverage re-sim {100 * np.mean([g['coverage'] for g in got.values()]):.3f}% vs csv "
            f"{100 * np.mean([ref[m]['coverage'] for m in got]):.3f}%; finished {sum(g['complete'] for g in got.values()):.0f}")
    log(f"\ntotal re-simulation CPU {cpu / 60:.1f} min, wall {(time.time() - t0) / 60:.1f} min; subset maps {subset}; "
        f"single maps {[s[0] for s in singles]}")
    log.save()
