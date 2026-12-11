"""Confirm and replay a locked deployment against the strongest historical team."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np

from .decision_experiment import file_sha
from .evaluate import write_csv
from .maps import digest
from .ship_maps import POOLS,load,prepare
from .ship_mission import ROOT, read, save
from .ship_tournament import deploy, stochastic, split_arm

OUT=ROOT/"confirmation"
SUITES=("nominal","sparse","dense")
DRAWS=(775103,775117)
METRICS=("unique_cells","unique_pois","coverage","poi_coverage","coverage_auc","seen","overlap",
         "sends","relay_cells","complete","objective")


def seal():
    roster=read(OUT/"roster.json")
    if len(roster)<3 or "release" not in roster or "historical" not in roster:
        raise ValueError("Missing shipping comparator")
    prepare(SUITES)
    sources=[p for p in Path("lunar").glob("*.py") if p.name not in ("mission.py","ship_figure.py")]
    files=[Path("SHIP_PROTOCOL.md"),OUT/"roster.json",*sources,
           *Path("native").glob("*.cpp"),*Path("native").glob("*.hpp")]
    for group in ("planner","learning","radio","radio_sweep","strip","selection","sham","roles"):
        base=ROOT/group
        files.extend(p for p in base.rglob("*") if p.is_file() and p.suffix in (".json",".npz",".sha256"))
    for group in ("hand","guard","hybrid","survey","forkfit","residual","banking"):
        folder=Path("results/slot")/group
        files.extend(p for p in folder.rglob("*.json") if p.name in
                     ("selected.json","selection.json","hand.json","coarse_16.json","best.json","candidates.json","summary.json"))
    from .decision_experiment import checkpoint
    files.extend(checkpoint("primitive",s) for s in range(101,607,101))
    files.append(Path("results/decision/relay_offline/runs/121.npz"))
    files.extend(p for p in POOLS.glob("*") if p.is_file())
    record=dict(draws=list(DRAWS),suites=list(SUITES),roster=roster,
                files={p.as_posix():file_sha(p) for p in sorted(set(files))})
    path=OUT/"seal.json"
    if path.exists() and read(path)!=record:
        raise ValueError("Shipping seal already exists with different inputs")
    save(path,record)


def sealed():
    record=read(OUT/"seal.json")
    if record["roster"]!=read(OUT/"roster.json") or record["draws"]!=list(DRAWS):
        raise ValueError("Confirmation design changed")
    for p,h in record["files"].items():
        if file_sha(p)!=h:
            raise ValueError(f"Frozen input changed: {p}")
    return record["roster"]


def rows_for(spec):
    return DRAWS if any(stochastic(split_arm(a)[0]) for a in spec["arms"]) else DRAWS[:1]


def run(job):
    suite,label,spec,draw=job
    dest=OUT/"episodes"/suite/label/f"{draw}.csv"
    if not dest.exists():
        write_csv(dest,deploy(spec,load(suite),draw))


@lru_cache(maxsize=3)
def weights(n):
    rng=np.random.default_rng(974017)
    return rng.multinomial(n,np.full(n,1/n),size=20000).astype(np.float64)/n


def derive(write):
    roster=sealed()
    all_means=[]; effects=[]; contrasts=[]; hashes={}
    for suite in SUITES:
        grids=load(suite)
        ids=[digest(g) for g in grids]
        den=np.array([[(g!=1).sum()-4,(g==2).sum()] for g in grids])
        panel={}
        for label,spec in roster.items():
            draws=[]
            from .ship_tournament import decisions,sites
            assigned=decisions(spec,sites(grids))
            for d in rows_for(spec):
                p=OUT/"episodes"/suite/label/f"{d}.csv"
                with p.open(newline="") as f:
                    records=list(csv.DictReader(f))
                if [(r["map_hash"],int(r["map"]),int(r["draw"]),r["team"]) for r in records]!=list(zip(ids,range(len(ids)),[d]*len(ids),assigned)):
                    raise ValueError(f"Unpaired map or release policy: {p}")
                x=np.array([[float(r[k]) for k in METRICS] for r in records])
                np.testing.assert_array_equal([[int(r["target"]),int(r["total_pois"])] for r in records],den)
                np.testing.assert_allclose(x[:,:2]/den,x[:,2:4],rtol=0,atol=1e-12)
                if not np.isfinite(x).all() or np.any(x[:,7]>64) or np.any(x[:,0]>den[:,0]) or np.any(x[:,1]>den[:,1]):
                    raise ValueError(f"Invalid mission: {p}")
                draws.append(x)
                hashes[p.as_posix()]=file_sha(p)
            x=np.mean(draws,axis=0)
            panel[label]=x
            threshold=float(np.mean([((a[:,2]>=.90)&(a[:,3]>=.90)).mean() for a in draws]))
            all_means.append(dict(suite=suite,team=label,maps=len(x),draws=len(draws),
                                  **dict(zip(METRICS,x.mean(0).tolist())),both_at_least_90pct=threshold,
                                  terrain_tenth_percentile=float(np.percentile(x[:,2],10)),
                                  science_tenth_percentile=float(np.percentile(x[:,3],10))))
        comparisons=[("release",label,effects) for label in roster if label!="release"]
        comparisons.extend((a,b,contrasts) for a,b in (
            ("matched_learned_radio","matched_hand_radio"),("transferred_one_bit","matched_hand_radio"),
            ("common_tuned","shuffled_training"),
            ("common_tuned","structured"),("common_tuned","fixed_sweep"),
            ("tuned_roles","shuffled_roles"),("tuned_roles","hand_roles"),("tuned_roles","common_tuned")))
        for team,label,table in comparisons:
            delta=panel[team]-panel[label]
            intervals=weights(len(delta))@delta[:,:5]
            for j,k in enumerate(METRICS[:5]):
                v=delta[:,j]; b=intervals[:,j]
                l,h=np.percentile(b,[1.25,98.75])
                table.append(dict(suite=suite,team=team,opponent=label,metric=k,difference=v.mean(),low975=l,high975=h,
                                    maps_won=int((v>0).sum()),maps_tied=int((v==0).sum()),maps=len(v)))
    for name,rows in (("means",all_means),("effects",effects),("controls",contrasts)):
        p=OUT/f"{name}.csv"
        if write:
            write_csv(p,rows)
        else:
            with p.open(newline="") as f:
                observed=list(csv.DictReader(f))
            if len(observed)!=len(rows):
                raise ValueError("Incomplete summary")
            for old,new in zip(observed,rows):
                for k,v in new.items():
                    if isinstance(v,str):
                        if old[k]!=v: raise ValueError("Unexpected label")
                    else:
                        np.testing.assert_allclose(float(old[k]),v,rtol=1e-10,atol=1e-9)
    inventory=dict(seal=file_sha(OUT/"seal.json"),episode_hashes=hashes,
                   distinct_terrains=sum(len(load(s)) for s in SUITES))
    if write:
        save(OUT/"verified.json",inventory)
    elif read(OUT/"verified.json")!=inventory:
        raise ValueError("Release inventory differs")
    print("Verified",inventory["distinct_terrains"],"disjoint held-out terrains and",len(hashes),"deployment groups",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("seal","run","analyze","verify"))
    ap.add_argument("--workers",type=int,default=6)
    a=ap.parse_args()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    if a.stage=="seal":
        seal()
    elif a.stage=="run":
        roster=sealed()
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(run,[(s,k,v,d) for s in SUITES for k,v in roster.items() for d in rows_for(v)]))
    else:
        derive(a.stage=="analyze")


if __name__=="__main__":
    main()
