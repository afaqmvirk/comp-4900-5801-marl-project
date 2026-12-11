"""Audit and summarize the handoff, equal-budget and new-training-seed experiments."""

import argparse
import csv
from functools import lru_cache
import itertools
import json
from pathlib import Path

import numpy as np

from .evaluate import write_csv
from .extension_maps import DATA
from .maps import digest, load_pool
from .replication import SEEDS as REPLICATION
from .study import SEEDS


ROOT = Path("results/extension")
METRICS = ("coverage_auc","coverage","complete","steps","poi_coverage","poi_time","seen",
           "relay_cells","sends","useful_send_fraction","overlap")
EXTRA = ("planner_action_share","time50","time90","time95","time99","time100",
         "hit50","hit90","hit95","hit99","hit100")


@lru_cache
def bootstrap_plan(k,m):
    rng = np.random.default_rng(209031)
    map_weights = rng.multinomial(m,np.full(m,1/m),size=10000).astype(float).T/m
    seed_weights = rng.multinomial(k,np.full(k,1/k),size=10000).astype(float).T/k
    signs = np.array(list(itertools.product((-1,1),repeat=k)))
    return map_weights,seed_weights,signs


def estimate(a):
    k,m = a.shape
    map_weights,seed_weights,signs = bootstrap_plan(k,m)
    sm = a.mean(1)
    paired = np.sum((a @ map_weights)*seed_weights,axis=0)
    blo,bhi = np.percentile(paired,[2.5,97.5])
    if k==5:
        samples = np.array(list(itertools.product(sm,repeat=k))).mean(1)
    else:
        samples = sm @ seed_weights
    slo,shi = np.percentile(samples,[2.5,97.5])
    sign_p = float(np.mean(abs((signs*sm).mean(1)) >= abs(sm.mean())-1.e-12))
    return {"mean":float(a.mean()),"cross_low":blo,"cross_high":bhi,
            "seed_low":slo if k>1 else "", "seed_high":shi if k>1 else "",
            "seeds":k,"maps":m,"positive_seed_means":int((sm>0).sum()),
            "sign_flip_p":sign_p if k>1 else ""}


@lru_cache
def hashes(side):
    return [digest(grid) for grid in load_pool(DATA/f"confirm{side}.npz")]


def load_group(path,side,seeds,metrics):
    data = {k:[] for k in metrics}
    for seed in seeds:
        with (path/f"{seed}.csv").open(newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda row:int(row["map"]))
        if [int(r["map"]) for r in rows] != list(range(200)) or [r["map_hash"] for r in rows]!=hashes(side):
            raise ValueError(f"Map alignment error in {path} seed {seed}")
        for k in metrics:
            a = np.array([float(r[k]) for r in rows])
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite {k}: {path} seed {seed}")
            data[k].append(a)
    return {k:np.stack(v) for k,v in data.items()}


def summarize_family(name):
    folder = ROOT/name
    means, differences, per_seed = [], [], []
    def describe(scale,label,values,seeds):
        for k,a in values.items():
            e = estimate(a)
            means.append(dict(scale=scale,method=label,metric=k,**e))
            for seed,value in zip(seeds,a.mean(1)):
                per_seed.append(dict(scale=scale,method=label,seed=seed,metric=k,mean=value))
    def contrast(scale,label,a,b):
        for k in a:
            differences.append(dict(scale=scale,contrast=label,metric=k,**estimate(a[k]-b[k])))
    if name=="handoff":
        for s,side in (("base",16),("large",64)):
            data = {}
            for method in ("full","frontier","selected","reverse"):
                data[method] = load_group(folder/"confirm"/s/method,side,SEEDS,METRICS+EXTRA)
                if method=="frontier":
                    for a in data[method].values():
                        if not np.all(a==a[0]):
                            raise ValueError("Deterministic frontier unexpectedly depends on seed")
                    describe(s,method,{k:v[:1] for k,v in data[method].items()},(0,))
                else:
                    describe(s,method,data[method],SEEDS)
            for control in ("full","frontier","reverse"):
                contrast(s,"selected_minus_"+control,data["selected"],data[control])
    elif name=="teams":
        for s,side,fixed in (("base",16,120),("large",64,480)):
            for method in ("full","frontier"):
                seeds = SEEDS if method=="full" else (0,)
                counts = {}
                for n in range(2,6):
                    for regime,limit in (("clock",fixed),("budget",3*fixed//n)):
                        label = f"{method}_{regime}_n{n}"
                        d = load_group(folder/s/f"n{n}_t{limit}"/method,side,seeds,METRICS)
                        counts[regime,n]=d
                        describe(s,label,d,seeds)
                for regime in ("clock","budget"):
                    contrast(s,method+"_"+regime+"_five_minus_two",counts[regime,5],counts[regime,2])
    elif name=="replication":
        d = {}
        for method in ("full","shared"):
            d[method] = load_group(folder/"confirm"/method,64,REPLICATION,METRICS)
            describe("large",method,d[method],REPLICATION)
        contrast("large","full_minus_shared",d["full"],d["shared"])
        for method in d:
            for seed in REPLICATION:
                with (folder/"runs"/method/str(seed)/"training.csv").open(newline="") as f:
                    if int(list(csv.DictReader(f))[-1]["steps"])!=1048576:
                        raise ValueError(f"incomplete seed {method}/{seed}")
    else:
        raise ValueError(name)
    write_csv(folder/"summary.csv",means)
    write_csv(folder/"contrasts.csv",differences)
    write_csv(folder/"seeds.csv",per_seed)
    print(name,len(means),"estimates",len(differences),"paired contrasts",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("families",nargs="+",choices=("teams","handoff","replication"))
    args = p.parse_args()
    for name in args.families:
        summarize_family(name)


if __name__=="__main__":
    main()
