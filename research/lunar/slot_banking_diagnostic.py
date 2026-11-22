"""Evaluate the frozen nonzero banking finalists before the primary hand fallback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np

from .decision_experiment import file_sha
from .evaluate import write_csv
from .maps import load_pool
from .slot_banking import BankMotor
from .slot_banking_learn import BankingSelector, FIT, METHODS, shortlist
from .slot_banking_study import COUNT, DEST, DRAW, METRICS, OUT, RADIOS, SEEDS, effects, freeze
from .slot_mission import evaluate
from .slot_study import radio


HERE=OUT/"diagnostic"
ROSTER=[(r,m,s) for r in RADIOS for m in METHODS for s in SEEDS]


def seal():
    selection={}
    dependencies=[DEST/"seal.json",Path("lunar/slot_banking_learn.py"),Path("lunar/slot_banking_study.py")]
    for s in SEEDS:
        record=FIT/str(s)/"selected.json"
        primary=json.loads(record.read_text())
        dependencies.append(record)
        selection[str(s)]={"hand":primary["hand"]}
        for kind in METHODS:
            path=FIT/str(s)/f"{kind}_check.npz"
            dependencies.append(path)
            with np.load(path) as archive:
                ids=shortlist(archive["finalists"],archive["reserve_all"])
                np.testing.assert_array_equal(ids,archive["advanced_indices"])
                candidates=archive["candidates"]
                assert np.all(candidates[0]==0) and np.array_equal(candidates[1:],archive["finalists"][ids])
                eligible=[i for i,z in enumerate(candidates) if np.any(z!=0)]
                if not eligible:
                    raise ValueError(f"No nonzero shortlisted candidate for {s}, {kind}")
                scores=archive["validation"][:,:,-1].mean(1)
                i=max(eligible,key=lambda j:scores[j])
                selection[str(s)][kind]=dict(weights=candidates[i].tolist(),shortlist_index=i,
                    original_finalist_index=ids[i-1],old_validation=dict(zip(METRICS,archive["validation"][i].mean(0).tolist())),
                    reserve=dict(zip(METRICS,archive["eligible_reserve"][i].mean(0).tolist())))
    freeze(HERE/"selection.json",selection)
    dependencies.append(HERE/"selection.json")
    files={p.as_posix():file_sha(p) for p in dependencies}
    source_name="lunar/slot_banking_diagnostic.py"
    source=Path(__file__)
    if (HERE/"seal.json").exists():
        published=json.loads((HERE/"seal.json").read_text())
        original=[p for p in published["files"] if p.endswith("/"+source_name)]
        if original:
            # The original manifest named this source by its absolute checkout path.
            # Recheck its archived bytes under that original label on every OS.
            source_name,=original
            source=HERE/"pretest_source.py"
    files[source_name]=file_sha(source)
    freeze(HERE/"seal.json",dict(scope="Separate diagnostic. Only after the preregistered banking guard reverted every learner and sham to the handwritten rule. Primary decisions and results retain their original interpretation.",
           timing="After primary confirmation launched, before its authors examined or received any new banking confirmation outcome; the selector uses only previously archived original validation.",
           selection="From the same three finalists already screened per fit and training method, exclude exact zero-parameter vectors. Choose the highest old 48-map validation joint objective, ignoring the guard; earliest finalist on ties. No extra policy, terrain search or training.",
           controls="Compare the six fixed nonzero learned finalists to six corresponding nonzero sham finalists, to b014, to the original Q2048 frontier and to the pre-existing b004 POI tie winner.",
           scope_of_inference="Diagnostic endpoints on existing split 98301. Use paired fit and map bootstrap intervals descriptively. Do not replace the primary fallback result.",
           declared_seed=81498301,roster=ROSTER,files=files))


def make_motor(seed,kind):
    record=json.loads((HERE/"selection.json").read_text())[str(seed)]
    return BankMotor(BankingSelector(record["hand"],record[kind]["weights"]))


def run_one(group):
    r,m,s=group
    p=HERE/"raw"/r/m/f"{s}.csv"
    if not p.exists():
        rows=evaluate(load_pool(DEST/"maps.npz"),radio(r),draw=DRAW,batch=64,motor_policy=make_motor(s,m))
        write_csv(p,rows)


def collect(path,ids):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if [(int(v["map"]),v["map_hash"],int(v["draw"])) for v in rows]!=list(zip(range(COUNT),ids,[DRAW]*COUNT)):
        raise ValueError(f"Wrong terrain, map order or draw in {path}")
    x=np.array([[float(v[k]) for k in METRICS] for v in rows])
    totals=np.array([[int(v["target"]),int(v["total_pois"])] for v in rows])
    np.testing.assert_allclose(x[:,:2]/totals,x[:,2:4],atol=1e-12,rtol=0)
    np.testing.assert_allclose(x[:,2:4].mean(1),x[:,4],atol=1e-12,rtol=0)
    return x


def audit(replay=False):
    seal()
    ids=json.loads((DEST/"terrain.json").read_text())["ids"]
    maps=load_pool(DEST/"maps.npz")
    rng=np.random.default_rng(81498301)
    sw=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=20000)/len(SEEDS)
    mw=rng.multinomial(COUNT,np.full(COUNT,1/COUNT),size=20000)/COUNT
    stats,means,hashes=[],[],{}
    for r in RADIOS:
        group={}
        for m in (*METHODS,"hand_bank","frontier","hand_poi"):
            raw=[]
            for s in SEEDS if m in METHODS else (0,):
                path=(HERE if m in METHODS else DEST)/"raw"/r/m/f"{s}.csv"
                x=collect(path,ids)
                raw.append(x)
                hashes[path.as_posix()]=file_sha(path)
                if replay and m in METHODS:
                    subset=np.array([61,311])
                    matched=evaluate(maps[subset],radio(r),draw=DRAW+4043,map_ids=subset,batch=1,
                                     motor_policy=make_motor(s,m))
                    np.testing.assert_array_equal([[v[k] for k in METRICS] for v in matched],x[subset])
            group[m]=np.stack(raw)
            means.extend(dict(radio=r,method=m,metric=k,mean=float(group[m][...,j].mean())) for j,k in enumerate(METRICS))
        for m,control in (("learned","sham"),("learned","hand_bank"),("learned","frontier"),
                          ("learned","hand_poi"),("sham","hand_bank")):
            for i,k in enumerate(METRICS):
                stats.append(dict(radio=r,comparison=m+"_minus_"+control,metric=k,
                                  **effects(group[m][...,i]-group[control][...,i],sw,mw)))
    for filename,rows in (("means.csv",means),("contrasts.csv",stats)):
        path=HERE/filename
        if replay:
            with path.open(newline="") as f:
                old=list(csv.DictReader(f))
            assert len(old)==len(rows)
            for a,b in zip(old,rows):
                for k,v in b.items():
                    if isinstance(v,str):
                        assert a[k]==v
                    else:
                        np.testing.assert_allclose(float(a[k]),v,rtol=1e-11,atol=1e-12)
        else:
            write_csv(path,rows)
    freeze(HERE/"verified.json",dict(seal=file_sha(HERE/"seal.json"),diagnostic_missions=len(ROSTER)*COUNT,
                                    source_episode_sha256=hashes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","run","verify"))
    p.add_argument("--workers",default=5,type=int,choices=range(1,7))
    args=p.parse_args()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    seal()
    if args.action=="run":
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(run_one,ROSTER))
        audit()
        audit(replay=True)
    elif args.action=="verify":
        audit(replay=True)
    print(args.action,"complete",flush=True)


if __name__=="__main__":
    main()
