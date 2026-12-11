"""Validate the entire run matrix, aggregate repeated maps within each training seed and pair contrasts."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .maps import digest, load_pool
from .evaluate import write_csv
from .study import ROOT, SCALES, SEEDS, TRANSFER, data


METRICS = ("coverage_auc","coverage","complete","steps","poi_time","overlap",
           "useful_send_fraction","seen","relay_cells","sends","failed_forward",
           "attempted_forward","poi_coverage")
FRACTIONS = ("coverage_auc","coverage","complete","overlap","useful_send_fraction","seen","poi_coverage")


def interval(values, unit="seed"):
    values = np.asarray(values, dtype=np.float64)
    if unit == "seed":
        if len(values) != 5:
            raise ValueError("The five paired training seeds are required")
        draws = np.array(list(itertools.product(range(5), repeat=5)))
    else:
        draws = np.random.default_rng(5801).integers(len(values), size=(10000,len(values)))
    low, high = np.percentile(values[draws].mean(1), [2.5,97.5])
    return float(values.mean()), float(low), float(high)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sensitivity(scale, paired):
    """Resample shared map IDs and training seeds separately; keep pairings intact."""
    rng = np.random.default_rng(580149)
    boot = []
    for _ in range(100):
        seeds = rng.integers(paired.shape[0], size=(100, paired.shape[0], 1))
        maps = rng.integers(paired.shape[1], size=(100, 1, paired.shape[1]))
        boot.extend(paired[seeds, maps].mean(axis=(1,2)))
    lo, hi = np.percentile(boot, [2.5,97.5])
    delta = paired.mean(axis=1)
    signs = np.array(list(itertools.product((-1,1), repeat=len(delta))))
    flip_p = np.mean(np.abs((signs*delta).mean(axis=1)) >= abs(delta.mean())-1.e-12)
    loo = (delta.sum()-delta)/(len(delta)-1)
    return dict(scale=scale,contrast="full_minus_shared",metric="coverage_auc",mean=float(delta.mean()),
                two_way_low=lo,two_way_high=hi,leave_one_seed_low=loo.min(),leave_one_seed_high=loo.max(),
                seed_wins=int((delta>0).sum()),two_sided_sign_flip_p=flip_p)


def check_rows(path, ids, horizon):
    rows = sorted(records(path), key=lambda r:int(r["map"]))
    if len(rows) != 100 or [r["map_hash"] for r in rows] != ids or [int(r["map"]) for r in rows] != list(range(100)):
        raise ValueError(f"Missing, duplicated, or mismatched held-out maps in {path}")
    raw = {k: np.array([float(r[k]) for r in rows]) for k in METRICS}
    if any(not np.isfinite(v).all() or (v < 0).any() for v in raw.values()):
        raise ValueError(f"Nonfinite or negative metric in {path}")
    if any((raw[k] > 1+1.e-6).any() for k in FRACTIONS):
        raise ValueError(f"Invalid fraction in {path}")
    if (raw["coverage_auc"] > raw["coverage"]+1.e-6).any() or (raw["coverage"] > raw["seen"]+1.e-6).any():
        raise ValueError(f"Coverage invariant failed in {path}")
    if ((raw["steps"] < horizon) & (raw["complete"] == 0)).any() or (raw["steps"]>horizon).any():
        raise ValueError(f"Horizon invariant failed in {path}")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    groups, seeds, summary, contrasts = {}, [], [], []
    digests = {}
    total_runs = total_steps = total_episodes = 0
    for scale, (_, _, nominal, horizon, steps, methods) in SCALES.items():
        conditions = {"nominal": (nominal,horizon,{})}
        if scale == "base":
            conditions.update(TRANSFER)
        for cond,(suite,limit,_) in conditions.items():
            if suite not in digests:
                digests[suite] = [digest(m) for m in load_pool(data(suite))]
            for method in (*methods,"frontier","random") if cond=="nominal" else ("full","shared"):
                hand = method in ("frontier","random")
                d = []
                for seed in (0,) if hand else SEEDS:
                    path = ROOT / "episodes" / scale / cond / method / f"{seed}.csv"
                    raw = check_rows(path, digests[suite], limit)
                    means = {k:float(v.mean()) for k,v in raw.items()}
                    seeds.append(dict(scale=scale,condition=cond,method=method,seed=seed,**means))
                    d.append(raw)
                    total_episodes += len(raw["coverage_auc"])
                    if cond == "nominal" and not hand:
                        run = ROOT / "runs" / scale / method / str(seed)
                        completion = json.loads((run / "complete.json").read_text())
                        if completion != {"joint_steps":steps, "seed":seed}:
                            raise ValueError(f"wrong run budget for {run}")
                        if int(records(run/"training.csv")[-1]["steps"]) != steps:
                            raise ValueError(f"short training run {run}")
                        total_runs += 1
                        total_steps += steps
                g = {k:np.stack([raw[k] for raw in d]) for k in METRICS}
                groups[(scale,cond,method)] = g
                for metric, a in g.items():
                    unit = "map" if hand else "seed"
                    mean,low,high = interval(a[0] if hand else a.mean(1), unit)
                    summary.append(dict(scale=scale,condition=cond,method=method,metric=metric,
                                        mean=mean,low=low,high=high,unit=unit,n=len(a[0]) if hand else len(a)))

    def contrast(scale, cond, label, terms):
        for metric in METRICS:
            paired = sum(weight * groups[(scale,c,m)][metric] for c,m,weight in terms)
            mean,low,high = interval(paired.mean(1))
            contrasts.append(dict(scale=scale,condition=cond,comparison=label,metric=metric,
                                  mean=mean,low=low,high=high,n_seeds=5,n_maps=100))
    for scale,cond,method in groups:
        if method != "full":
            continue
        peers = [m for s,c,m in groups if s==scale and c==cond and m!="full"]
        for other in peers:
            contrast(scale,cond,"full_minus_"+other,[(cond,"full",1),(cond,other,-1)])
    for cond in ("blackout","no_peers","range6","team2","team4","team5"):
        for method in ("full","shared"):
            contrast("base",cond,method+"_change_from_nominal",[(cond,method,1),("nominal",method,-1)])
    for effect, terms in {
        "difference_main":[("full",.5),("difference",.5),("shaping",-.5),("shared",-.5)],
        "shaping_main":[("full",.5),("shaping",.5),("difference",-.5),("shared",-.5)],
        "interaction":[("full",1),("shared",1),("difference",-1),("shaping",-1)]}.items():
        contrast("base","nominal",effect,[("nominal",m,w) for m,w in terms])
    write_csv(ROOT/"seed_means.csv",seeds)
    write_csv(ROOT/"summary.csv",summary)
    write_csv(ROOT/"contrasts.csv",contrasts)
    write_csv(ROOT/"sensitivity.csv",[
        sensitivity(scale,groups[scale,"nominal","full"]["coverage_auc"]
                    -groups[scale,"nominal","shared"]["coverage_auc"])
        for scale in SCALES])
    audit = dict(training_runs=total_runs,joint_training_steps=total_steps,
                 rover_training_decisions=3*total_steps,heldout_episodes=total_episodes,
                 evaluation_files=len(seeds),unique_heldout_maps=sum(map(len,digests.values())))
    (ROOT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
