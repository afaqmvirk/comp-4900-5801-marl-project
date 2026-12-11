"""Sealed fresh-map study of an optional deadline return to known lander contact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np

from .decision_experiment import file_sha
from .evaluate import write_csv
from .maps import digest, load_pool, make_map
from .slot_learn import write_json
from .slot_mission import evaluate
from .slot_study import radio


OUT = Path("results/slot/banking")
DEST = OUT/"confirm"
SEEDS = (113,227,353,479,601,743)
SPLIT, COUNT, DRAW = 98301, 384, 799331
RADIOS = ("hand","transfer")
METHODS = ("learned","sham","hand_bank","frontier")
METRICS = ("unique_cells","unique_pois","coverage","poi_coverage","objective")


def freeze(path,record):
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(record)):
            raise ValueError(f"Frozen evidence differs: {path}")
    else:
        write_json(path,record)


def groups():
    return [(r,m,s) for r in RADIOS for m in METHODS
            for s in (SEEDS if m in ("learned","sham") else (0,))]


def full_roster():
    # The separate POI-validation tie winner was recorded after hand selection
    # and before any new terrain was scored. Keep the original primary roster.
    return groups()+[(r,"hand_poi",0) for r in RADIOS]


def protocol():
    freeze(DEST/"protocol.json",dict(
        question="Can mission-trained timing of a committed return to a personally known contact improve final delivery?",
        scope="Separate supplemental confirmation. Fresh maps and all controller choices fixed before scoring any new terrain.",
        radios=list(RADIOS), primary_radio="h252 (joint original hand winner)", sensitivity_radio="Direct frozen Transfer(121)",
        stage="64 by 64 nominal mission, 512 ticks, shared slot every 8 ticks, three rovers",
        split=SPLIT,maps=COUNT,paired_action_draw=DRAW,fit_seeds=SEEDS,
        conditions="Every movement and radio controller here is deterministic. One trajectory per unique map and frozen policy. A second draw would duplicate its outcome.",
        controls="Independent objective-ranked optimizer, matched random-rank optimizer, best same-option hand rule, original Q2048 frontier with no bank commitment",
        primary_contrasts=["learned minus hand_bank","learned minus frontier","learned minus sham"],
        primary_endpoints=["coverage","poi_coverage"],report=METRICS,
        interval="Average paired differences, independently resample common terrain IDs and matched learning/sham fit seeds; exact-map contribution retained for deterministic controls. 20,000 draws; 99.1667% two-sided percentile intervals across three contrasts and two endpoints under the primary radio. Include 95% intervals and report all results.",
        bootstrap_rng=543098301, roster=groups()))
    freeze(DEST/"extra_hand_control.json",dict(
        timing="Added following the original-validation hand selection and before new terrain generation or scoring.",
        endpoint_selector="Earliest best validation POI rule b004 tied b014 on validation POIs. The original joint and terrain rule remains b014.",
        deployment=[(r,"hand_poi",0) for r in RADIOS],
        interpretation="Descriptive sensitivity, additional to the three frozen primary controls."))


def terrain():
    path=DEST/"maps.npz"
    if path.exists():
        maps=load_pool(path)
    else:
        rng=np.random.default_rng(np.random.SeedSequence([58014900,SPLIT]))
        grids=[]
        while len(grids)<COUNT:
            grid,_=make_map(rng,64,.15)
            if grid is not None:
                grids.append(grid)
        maps=np.stack(grids)
        np.savez_compressed(path,maps=maps)
    previous=list(Path("data").rglob("*.npz"))+list(Path("results/decision/terrain/maps").glob("*.npz"))
    previous.extend(Path("results/slot").glob("*/maps.npz"))
    old={digest(g) for p in previous for g in load_pool(p)}
    ids=[digest(g) for g in maps]
    if len(ids)!=COUNT or len(set(ids))!=COUNT or old.intersection(ids):
        raise ValueError("Banking terrain is not unique and disjoint")
    freeze(DEST/"terrain.json",dict(split=SPLIT,count=COUNT,terrain_sha256=digest(maps),
           ids=ids,previous_pools={p.as_posix():file_sha(p) for p in sorted(previous)}))
    return maps


def motor(method,seed):
    from .slot_banking import BankMotor, HandRule, load_hand
    if method=="frontier":
        from .slot_hybrid import load_motor
        return load_motor(101,"hand_nav")
    if method in ("hand_bank","hand_poi"):
        return BankMotor(HandRule(load_hand("poi_coverage" if method=="hand_poi" else "objective")))
    from .slot_banking_learn import load_selector
    return BankMotor(load_selector(seed,method))


def seal():
    protocol()
    terrain()
    for _,m,s in full_roster():
        motor(m,s)
    files = [Path(p) for p in ("lunar/slot_banking.py","lunar/slot_banking_learn.py",
        "lunar/slot_banking_study.py","native/slot_banking_bridge.cpp","native/sim.cpp","native/features.cpp",
        "native/slot_bridge.cpp","lunar/slot_mission.py","lunar/slot_env.py","lunar/slot_hand.py",
        "lunar/slot_hybrid.py","results/slot/hand/selected.json","results/slot/hybrid/101/selected.json")]
    files.extend([radio("transfer").path,DEST/"maps.npz",DEST/"terrain.json",DEST/"protocol.json",DEST/"extra_hand_control.json"])
    for folder in ("hand","learn"):
        files.extend(p for p in (OUT/folder).rglob("*") if p.suffix in (".json",".npz",".csv",".sha256"))
    freeze(DEST/"seal.json",dict(files={p.as_posix():file_sha(p) for p in sorted(files)}, roster=full_roster()))


def run_one(group):
    r,m,s=group
    path=DEST/"raw"/r/m/f"{s}.csv"
    if path.exists():
        return
    rows=evaluate(load_pool(DEST/"maps.npz"),radio(r),draw=DRAW,batch=64,motor_policy=motor(m,s))
    write_csv(path,rows)


def effects(x,sw,mw):
    val=(mw@x.T)*sw
    sample=val.sum(1)
    low99,low95,high95,high99=np.percentile(sample,[100*.05/12,2.5,97.5,100*(1-.05/12)])
    return dict(mean=float(x.mean()),low95=float(low95),high95=float(high95),low99167=float(low99),
                high99167=float(high99),positive_fit_means=int((x.mean(1)>0).sum()),fits=len(x),maps=COUNT)


def audit(replay=False):
    seal()
    ids=json.loads((DEST/"terrain.json").read_text())["ids"]
    maps=load_pool(DEST/"maps.npz")
    rows_by_radio={r:{} for r in RADIOS}
    hashes={}
    for r,m,s in full_roster():
        path=DEST/"raw"/r/m/f"{s}.csv"
        with path.open(newline="") as file:
            rows=list(csv.DictReader(file))
        if [(a["map_hash"],int(a["map"]),int(a["draw"])) for a in rows]!=list(zip(ids,range(COUNT),[DRAW]*COUNT)):
            raise ValueError(f"Invalid episode order or stream in {path}")
        a=np.array([[float(rec[k]) for k in METRICS] for rec in rows])
        den=np.array([[int(rec["target"]),int(rec["total_pois"])] for rec in rows])
        np.testing.assert_allclose(a[:,:2]/den,a[:,2:4],rtol=0,atol=1e-12)
        np.testing.assert_allclose(a[:,2:4].mean(1),a[:,4],rtol=0,atol=1e-12)
        if any(float(rec["sends"])>64 for rec in rows):
            raise ValueError("Slot quota exceeded")
        rows_by_radio[r].setdefault(m,[]).append(a)
        hashes[path.as_posix()]=file_sha(path)
        if replay:
            subset=np.array([43,COUNT-11])
            # A different draw and separate single-lane environment must produce the
            # same terminal counts for every deterministic radio/motor combination.
            observed=evaluate(maps[subset],radio(r),draw=DRAW+9181,map_ids=subset,batch=1,motor_policy=motor(m,s))
            for i,obs in zip(subset,observed):
                for k,v in obs.items():
                    if k=="draw":
                        continue
                    value=rows[i][k]
                    if not (value==v if isinstance(v,str) else float(value)==v):
                        raise ValueError(f"Independent replay differs in {path}, map {i}, field {k}")
    rng=np.random.default_rng(543098301)
    sw=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=20000)/len(SEEDS)
    mw=rng.multinomial(COUNT,np.full(COUNT,1/COUNT),size=20000)/COUNT
    means,contrasts,per_fit=[],[],[]
    for r,panel in rows_by_radio.items():
        panel={m:np.stack(values) for m,values in panel.items()}
        for m,a in panel.items():
            means.extend(dict(radio=r,method=m,metric=k,mean=float(a[...,i].mean()),fits=len(a),maps=COUNT)
                         for i,k in enumerate(METRICS))
        for b in ("hand_bank","frontier","sham","hand_poi"):
            delta=panel["learned"]-panel[b]
            for i,k in enumerate(METRICS):
                stats=effects(delta[...,i],sw,mw)
                contrasts.append(dict(radio=r,comparison="learned_minus_"+b,metric=k,**stats))
                per_fit.extend(dict(radio=r,comparison="learned_minus_"+b,metric=k,seed=s,estimate=float(v))
                               for s,v in zip(SEEDS,delta[...,i].mean(1)))
    for name,listed in (("means",means),("contrasts",contrasts),("fits",per_fit)):
        if replay:
            with (DEST/f"{name}.csv").open(newline="") as f:
                saved=list(csv.DictReader(f))
            if len(saved)!=len(listed):
                raise ValueError("Incomplete derived table")
            for a,b in zip(saved,listed):
                for key,value in b.items():
                    if isinstance(value,str):
                        assert a[key]==value
                    else:
                        np.testing.assert_allclose(float(a[key]),value,rtol=1e-11,atol=1e-12)
        else:
            write_csv(DEST/f"{name}.csv",listed)
    freeze(DEST/"verified.json",dict(seal=file_sha(DEST/"seal.json"),episodes=len(hashes)*COUNT,
                                    hashes=hashes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("plan","seal","run","verify"))
    p.add_argument("--workers",type=int,choices=range(1,7),default=4)
    args=p.parse_args()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    protocol()
    if args.operation in ("seal","run"):
        seal()
    if args.operation=="run":
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(run_one,full_roster()))
        audit()
        audit(replay=True)
    elif args.operation=="verify":
        audit(replay=True)
    print(args.operation,"complete",flush=True)


if __name__=="__main__":
    main()
