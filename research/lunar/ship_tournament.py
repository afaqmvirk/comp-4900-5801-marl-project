"""Development tournament and landing-site dispatch using only public launch coordinates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import os
from pathlib import Path
import numpy as np

from .evaluate import write_csv
from .maps import load_pool
from .ship_maps import load
from .ship_mission import ROOT,read,save,run_team
from .slot_hybrid import SEEDS
from .slot_survey import SEEDS as SURVEY_SEEDS

DRAW=411731
SECOND=411743
TRAIN_IDS=np.random.default_rng(712509).choice(1024,320,replace=False)
OLD=(["frontier","bank","bank-poi","survey-hand"]+
     [f"{m}-{s}" for m in ("fixed_mix","hybrid") for s in SEEDS]+
     [f"survey-{s}" for s in SURVEY_SEEDS])
BASE_RADIOS=["hand","h063","fork","transfer","residual"]
FIELDS=("objective","coverage","poi_coverage","unique_cells","unique_pois","coverage_auc","overlap","sends")


def stochastic(name):
    return name.startswith(("fixed_mix-","hybrid-"))


def split_arm(arm):
    return arm.split("+",1)


@lru_cache(maxsize=2)
def grids(dataset):
    if dataset=="train":
        return load_pool("data/train64.npz")[TRAIN_IDS]
    return load(dataset)


def sites(maps):
    locations=[]
    for grid in maps:
        yy,xx=np.nonzero(grid==3)
        if len(xx)!=1:
            raise ValueError("Expected one public lander")
        locations.append((float(xx[0])/(len(grid)-1),float(yy[0])/(len(grid)-1)))
    return np.array(locations)


def raw_path(arm,dataset,draw):
    return ROOT/"tournament"/dataset/arm/f"{draw}.csv"


def draws(arm,dataset):
    if dataset=="development" and stochastic(split_arm(arm)[0]):
        return (DRAW,SECOND)
    return (DRAW,)


def generate(job):
    arm,dataset,draw,refresh=job
    dest=raw_path(arm,dataset,draw)
    if dest.exists() and not refresh:
        return
    maps=grids(dataset)
    kwargs={"map_ids":TRAIN_IDS} if dataset=="train" else {}
    rows=run_team(maps,*split_arm(arm),draw=draw,**kwargs)
    write_csv(dest,rows)


def race(arms,workers,refresh=False):
    jobs=[(a,s,d,refresh) for s in ("train","development") for a in arms for d in draws(a,s)
          if refresh or not raw_path(a,s,d).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(generate,jobs),1):
            if i%40==0 or i==len(jobs):
                print("Development runs",i,"/",len(jobs),flush=True)


@lru_cache(maxsize=1000)
def outcomes(arm,dataset):
    arrays=[]
    for d in draws(arm,dataset):
        with raw_path(arm,dataset,d).open(newline="") as f:
            rows=list(csv.DictReader(f))
        arrays.append([[float(r[k]) for k in FIELDS] for r in rows])
    return np.mean(arrays,axis=0)


def top(arms,values,k):
    return [arms[i] for i in np.argsort(-values,kind="stable")[:k]]


def kernel_prediction(points,archive,score,length,prior):
    distance=((points[:,None]-archive[None])**2).sum(axis=2)
    weight=np.exp(-distance/(2*length**2))
    return (weight@score+prior*score.mean(axis=0))/(weight.sum(axis=1,keepdims=True)+prior)


def decisions(spec,coordinates):
    arms=spec["arms"]
    if spec["kind"]=="fixed":
        return [arms[0]]*len(coordinates)
    pred=kernel_prediction(coordinates,np.array(spec["sites"]),np.array(spec["advantages"]),
                           spec["length"],spec["prior"])
    return [arms[i] for i in np.argmax(pred,axis=1)]


def fit(label,arms):
    if not arms:
        raise ValueError("No teams available")
    dev={a:outcomes(a,"development") for a in arms}
    train=np.array([outcomes(a,"train")[:,0] for a in arms]).T
    train_score=train.mean(0)
    records=[dict(team=a,kind="fixed",**dict(zip(FIELDS,dev[a].mean(0).tolist()))) for a in arms]
    best=top(arms,np.array([dev[a][:,0].mean() for a in arms]),1)[0]
    best_spec=dict(kind="fixed",arms=[best])
    best_score=dev[best][:,0].mean()
    winners={key:(dev[name][:,j].mean(),dict(kind="fixed",arms=[name]))
             for j,key in ((1,"terrain"),(2,"science"),(3,"cells"),(4,"points"))
             for name in [max(arms,key=lambda arm:dev[arm][:,j].mean())]}
    coords=sites(grids("train"))
    test_coords=sites(grids("development"))
    for n in (4,12):
        # Allocate candidate slots across distinct motor families before filling extras.
        ranked=top(arms,train_score,len(arms))
        distinct=list(dict.fromkeys(a.split("+")[0] for a in ranked))
        chosen=[next(a for a in ranked if a.split("+")[0]==m) for m in distinct][:n]
        if len(chosen)<2:
            continue
        col=[arms.index(a) for a in chosen]
        score=train[:,col]
        advantage=score-score.mean(1,keepdims=True)
        for length,prior in ((.12,4.),(.22,8.),(.35,12.)):
            spec=dict(kind="site",arms=chosen,sites=coords.tolist(),advantages=advantage.tolist(),
                      length=length,prior=prior)
            pick=decisions(spec,test_coords)
            data=np.array([dev[a][i] for i,a in enumerate(pick)])
            records.append(dict(team=f"site_{n}_{length}",kind="site",**dict(zip(FIELDS,data.mean(0).tolist()))))
            val=data[:,0].mean()
            if val>best_score:
                best_spec,best_score=spec,val
            for j,key in ((1,"terrain"),(2,"science"),(3,"cells"),(4,"points")):
                if data[:,j].mean()>winners[key][0]:
                    winners[key]=(data[:,j].mean(),spec)
    out=ROOT/"selection"
    write_csv(out/f"{label}_ranking.csv",sorted(records,key=lambda r:-r["objective"]))
    save(out/f"{label}.json",best_spec)
    for key,(_,spec) in winners.items():
        save(out/f"{label}_{key}.json",spec)
    print(label,"best single",best,"chosen",best_spec["kind"],best_score,flush=True)
    return best_spec


def deploy(spec,maps,draw,map_ids=None):
    ids=np.arange(len(maps)) if map_ids is None else np.asarray(map_ids)
    arms=np.array(decisions(spec,sites(maps)))
    rows={}
    for a in sorted(set(arms)):
        indices=np.flatnonzero(arms==a)
        data=run_team(maps[indices],*split_arm(a),draw=draw,map_ids=ids[indices])
        rows.update({row["map"]:dict(team=a,**row) for row in data})
    return [rows[int(i)] for i in ids]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("race","fit"))
    ap.add_argument("--motors",nargs="+",default=OLD)
    ap.add_argument("--radios",nargs="+",default=BASE_RADIOS)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--label",default="historical")
    ap.add_argument("--refresh",action="store_true")
    args=ap.parse_args()
    for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[var]="1"
    arms=[m+"+"+r for m in args.motors for r in args.radios]
    if args.action=="race":
        race(arms,args.workers,args.refresh)
    else:
        fit(args.label,arms)


if __name__=="__main__":
    main()
