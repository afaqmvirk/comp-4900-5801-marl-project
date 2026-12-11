"""Fit the packet-receipt radio alongside a fixed deterministic sweep navigator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from .decision_experiment import file_sha, json_write
from .evaluate import write_csv
from .maps import load_pool
from . import ship_radio as history
from .ship_mission import missions
from .team_planner import controls, load_motor


OUT=history.OUT/"sweep"
SEEDS=(521,719,941)
BASES=("h063","h252","fork","residual","transfer","qlearned","qhand")


def previously(name):
    return history.load_radio({"qlearned":"learned","qhand":"hand"}.get(name,name))


def load_radio(name="selected"):
    if name in BASES:
        return previously(name)
    s=json.loads((OUT/"selection.json").read_text())
    k=s["choices"].get(name,name)
    return previously(k) if k in BASES else history.ReceiptRadio(s["vectors"][k])


def outcomes(pool,ids,vectors):
    ds=[]
    for first in range(0,len(vectors),4):
        block=np.array(vectors[first:first+4])
        lanes=np.tile(ids,len(block))
        radio=history.ReceiptRadio(np.repeat(block,len(ids),axis=0))
        rows=missions(pool[lanes],load_motor("sweep"),radio,map_ids=lanes,batch=len(lanes))
        ds.extend(np.array([[r[k] for k in history.FIELDS] for r in rows]).reshape(len(block),len(ids),-1))
    return np.asarray(ds)


def fit(seed):
    dest=OUT/"fit"/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"finalists.npz").exists():
        return
    rng=np.random.default_rng(691433+seed)
    train=load_pool(history.TRAIN)
    # Start two searches from frontier-fitted controls, and one broad independent search.
    init=history.load_radio("learned" if seed==521 else "hand").vectors
    if seed==941:
        init=np.array([.45,.5,.5,.25,6.5,8,.2,2.,.5,.1])
    best=np.clip(init+.15*history.SPREAD*rng.normal(size=len(init)),history.LOW,history.HIGH)
    center=best.copy()
    scale=history.SPREAD.copy()
    finals=[]
    for gen in range(7):
        ids=rng.choice(len(train),16,replace=False)
        delta=rng.normal(size=(6,len(center)))*scale
        choices=np.clip(np.vstack((center,best,center+delta,center-delta)),history.LOW,history.HIGH)
        values=outcomes(train,ids,choices)
        rank=np.argsort(-values[:,:,0].mean(axis=1),kind="stable")
        elite=choices[rank[:4]]
        best=elite[0].copy()
        center=.35*center+.65*elite.mean(axis=0)
        scale=np.maximum(.18*history.SPREAD,.4*scale+.6*elite.std(axis=0))
        finals.extend([best.copy(),center.copy()])
        np.savez_compressed(dest/f"round{gen}.npz",map_ids=ids,vectors=choices,metrics=values,rank=rank)
    np.savez_compressed(dest/"finalists.npz",vectors=finals)
    print("Fitted sweep radio",seed,flush=True)


def validate(args):
    labels,vectors=args
    maps=load_pool(history.VALID)
    ids=np.arange(len(maps))
    if vectors is None:
        rows=missions(maps,load_motor("sweep"),previously(labels[0]),map_ids=ids,batch=len(ids))
        return [dict(name=labels[0],map=r["map"],**{k:r[k] for k in history.FIELDS}) for r in rows]
    values=outcomes(maps,ids,vectors)
    return [dict(name=label,map=int(i),**dict(zip(history.FIELDS,values[j,i])))
            for j,label in enumerate(labels) for i in ids]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if not 1<=args.workers<=4:
        raise ValueError("Use at most four workers")
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=SEEDS,train=file_sha(history.TRAIN),valid=file_sha(history.VALID),
                  navigator=controls()["sweep"],clock=512,period=8,params=history.PARAM,
                  search="7 generations x 14 mission-scored candidates x 16 original training maps/seed; 14 incumbents/centers per seed advance",
                  objective="mean final delivered science cell and point of interest fractions",
                  validation="All 48 original validation maps; select highest mean joint, retain independent learned and same-information hand winners",
                  original_receipt_selection=file_sha(history.OUT/"selection.json"))
    path=OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError("Sweep radio registration changed")
    json_write(path,protocol)
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(fit,SEEDS))
        candidates=history.hand_rules()
        for seed in SEEDS:
            with np.load(OUT/"fit"/str(seed)/"finalists.npz") as z:
                candidates.update({f"sweep_{seed}_{i:02d}":x.tolist() for i,x in enumerate(z["vectors"])})
        names=list(candidates)
        jobs=[([k],None) for k in BASES]+[(names[j:j+3],[candidates[k] for k in names[j:j+3]]) for j in range(0,len(names),3)]
        rows=[r for data in ex.map(validate,jobs) for r in data]
    scores=[dict(name=k,**{f:float(np.mean([r[f] for r in rows if r["name"]==k])) for f in history.FIELDS})
            for k in [*BASES,*names]]
    write_csv(OUT/"validation_episodes.csv",rows)
    write_csv(OUT/"validation_scores.csv",scores)
    def best(group):
        return max((r for r in scores if r["name"] in group),key=lambda r:r["objective"])["name"]
    choices=dict(selected=best([*BASES,*names]),learned=best([k for k in names if k.startswith("sweep_")]),
                 hand=best([k for k in names if k.startswith("hand_")]))
    json_write(OUT/"selection.json",dict(choices=choices,vectors={k:candidates[k] for k in set(choices.values()) if k in candidates},
        source=file_sha(__file__),packet_source=file_sha("native/ship_radio_bridge.cpp"),source_radio=file_sha(history.__file__),
        navigator_source=file_sha("native/team_planner.cpp"),episodes=file_sha(OUT/"validation_episodes.csv")))
    print(choices,flush=True)


if __name__=="__main__":
    main()
