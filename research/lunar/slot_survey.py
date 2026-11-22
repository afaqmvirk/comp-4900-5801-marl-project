"""Learn frontier rankings from terminal science deliveries in the unchanged shared-slot mission."""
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
from .slot_maps import historical
from .slot_mission import evaluate
from .slot_results import weights as bootstrap_weights
from .slot_study import immutable, radio

OUT = Path("results/slot/survey")
SEEDS = (37,71,109,137,167,199)
METRICS = ("unique_cells","unique_pois","coverage","poi_coverage","objective")
SPLIT, TEST_SIZE = 98201, 384
DRAWS = 791901  # Each deployed policy is deterministic.
INITIAL = np.array([.75,.4,.4,.3,0.,.45])
BASE = np.r_[INITIAL, INITIAL, 2.]
SCALE = np.array([1.6,1.25,1.25,.8,1.15,1.25]*2 + [1.8])
SOURCES = ("lunar/slot_survey.py","lunar/slot_frontiers.py","native/survey_bridge.cpp",
           "SURVEY_PROTOCOL.md","results/slot/seals/motion.json","data/train64.npz","data/val64.npz")


class Survey:
    def __init__(self, vectors):
        self.vectors = np.atleast_2d(vectors).astype(np.float32)

    def motor(self,env,local,mask,u):
        from .slot_frontiers import proposals
        v = np.broadcast_to(self.vectors, (len(local),13))
        late = local[:,0,72:73] >= .5
        w = np.column_stack((np.ones(len(v)), np.where(late,v[:,6:12],v[:,:6])))
        return proposals(env,w,v[:,-1])


def priors():
    # All weights after the fixed negative distance term, in declared feature order.
    families = {
        "nearest": [0,0,0,0,0,0], "information": [1.5,0,0,0,0,0],
        "sectors": [0,1,0,0,0,0], "space_peers": [0,0,1,0,0,0],
        "keep_heading": [0,0,0,.75,0,0], "stay_close": [0,0,0,0,.75,0],
        "macro_regions": [0,0,0,0,0,1.5], "seek_outer": [.5,.5,0,0,-1.,.5],
        "balanced": INITIAL.tolist(), "survey": [1.25,.75,.5,.25,-.25,1],
        "information_heading": [2,0,0,.6,0,0], "space_information": [1,1,1,0,0,1],
        "range": [.5,0,.5,0,-.8,1.5], "return": [1,0,0,.4,.8,.25],
    }
    choices={}
    for f in families:
        for margin in (0.,1.5,3.,5.):
            choices[f"{f}_margin{margin}"]=np.r_[families[f],families[f],margin]
    for early in ("balanced","survey","range","space_information"):
        for late in ("return","stay_close","information_heading"):
            for margin in (1.5,3.):
                choices[f"{early}_then_{late}_margin{margin}"]=np.r_[families[early],families[late],margin]
    return choices


def outcomes(maps,ids,vectors):
    result=[]
    for start in range(0,len(vectors),4):
        block=np.array(vectors[start:start+4])
        lanes=np.tile(ids,len(block))
        rows=evaluate(maps[lanes],radio("hand"),map_ids=lanes,batch=len(lanes),
                      motor_policy=Survey(np.repeat(block,len(ids),axis=0)))
        if [r["map"] for r in rows]!=list(lanes):
            raise ValueError("Misordered survey lanes")
        result.extend(np.array([[r[k] for k in METRICS] for r in rows]).reshape(len(block),len(ids),-1))
    return np.array(result)


def bound(vector):
    x=np.clip(vector,-4,4)
    x[...,-1]=np.clip(vector[...,-1],0,7)
    return x


def fit(seed):
    dest=OUT/"fit"/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"selected.json").exists():
        return
    train,val=load_pool("data/train64.npz"),load_pool("data/val64.npz")
    fit_rng=np.random.default_rng(78100+seed)
    noise_rng=np.random.default_rng(92300+seed)
    initial=bound(BASE+.45*SCALE*fit_rng.standard_normal(len(BASE)))
    centers={k:initial.copy() for k in ("learned","sham")}
    scales={k:SCALE.copy() for k in centers}
    incumbents={k:initial.copy() for k in centers}
    finals={k:[] for k in centers}
    for g in range(7):
        ids=fit_rng.choice(len(train),16,replace=False)
        eps=fit_rng.standard_normal((6,len(BASE)))
        for k in centers:
            center,scale=centers[k],scales[k]
            pop=bound(np.vstack((center,incumbents[k],center+eps*scale,center-eps*scale)))
            if k=="learned":
                rewards=outcomes(train,ids,pop)
                rank=np.argsort(-rewards[:,:,-1].mean(1),kind="stable")
            else:
                rewards=np.empty((0,))
                rank=noise_rng.permutation(len(pop))
            elite=pop[rank[:4]]
            incumbents[k]=elite[0].copy()
            centers[k]=.35*center+.65*elite.mean(0)
            scales[k]=np.maximum(.2*SCALE,.35*scale+.65*elite.std(0))
            finalists=np.stack((incumbents[k],centers[k]))
            finals[k].extend(finalists)
            np.savez_compressed(dest/f"{k}_{g}.npz",population=pop,rank=rank,train_ids=ids,
                                metrics=rewards,finalists=finalists)
    chosen={"seed":seed,"initial":initial.tolist()}
    for k in centers:
        values=outcomes(val,np.arange(len(val)),finals[k])
        index=int(values[:,:,-1].mean(1).argmax())
        np.savez_compressed(dest/f"{k}_validation.npz",vectors=finals[k],metrics=values)
        chosen[k]=np.asarray(finals[k][index]).tolist()
        chosen[k+"_index"]=index
    immutable(dest/"selected.json",chosen)
    print("Frontier fit",seed,"finished",flush=True)


def hand():
    dest=OUT/"fit"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"hand.json").exists():
        return
    bank=priors()
    val=load_pool("data/val64.npz")
    scores=outcomes(val,np.arange(len(val)),list(bank.values()))
    np.savez_compressed(dest/"hand_validation.npz",metrics=scores,names=list(bank),vectors=list(bank.values()))
    ix=int(scores[:,:,-1].mean(1).argmax())
    winner=list(bank)[ix]
    immutable(dest/"hand.json",dict(name=winner,index=ix,vector=bank[winner].tolist(),count=len(bank)))
    print("Selected same-code hand frontier",winner,flush=True)


def maps_for_test():
    path=OUT/"maps.npz"
    if not path.exists():
        rng=np.random.default_rng(np.random.SeedSequence([58014900,SPLIT]))
        grids=[]
        while len(grids)<TEST_SIZE:
            grid,_=make_map(rng,64,.15)
            if grid is not None:
                grids.append(grid)
        np.savez_compressed(path,maps=grids)
    grids=load_pool(path)
    ids=[digest(g) for g in grids]
    prior=historical()
    manifest=json.loads(Path("data/slot/manifest.json").read_text())
    prior.update(i for entry in manifest.values() for i in entry["ids"])
    for name in ("component","guard"):
        for other in (OUT.parent/name).rglob("*.npz"):
            with np.load(other) as data:
                for key in ("maps","grids","terrain"):
                    if key in data and data[key].ndim==3:
                        prior.update(digest(g) for g in data[key])
    if len(set(ids))!=TEST_SIZE or prior.intersection(ids):
        raise ValueError("Repeated frontier test terrain")
    immutable(OUT/"map_ids.json",dict(split=SPLIT,ids=ids,digest=digest(grids)))
    return grids


def selected():
    bank=priors()
    with np.load(OUT/"fit/hand_validation.npz") as evidence:
        np.testing.assert_array_equal(evidence["vectors"],list(bank.values()))
        ix=int(evidence["metrics"][:,:,-1].mean(1).argmax())
    winner=json.loads((OUT/"fit/hand.json").read_text())
    assert winner["name"]==list(bank)[ix] and winner["vector"]==bank[list(bank)[ix]].tolist()
    specs={(0,"hand_scorer"):winner["vector"],(0,"old_frontier"):None}
    for seed in SEEDS:
        dest=OUT/"fit"/str(seed)
        record=json.loads((dest/"selected.json").read_text())
        specs[seed,"initial"]=record["initial"]
        for method in ("sham","learned"):
            with np.load(dest/f"{method}_validation.npz") as data:
                j=int(data["metrics"][:,:,-1].mean(1).argmax())
                assert data["vectors"][j].tolist()==record[method] and j==record[method+"_index"]
            specs[seed,method]=record[method]
    return specs


def observe(arg):
    r,seed,method,v=arg
    dest=OUT/"episodes"/r/method/f"{seed}.csv"
    if dest.exists():
        return
    from .slot_hybrid import load_motor
    motor=load_motor(101,"hand_nav") if v is None else Survey(v)
    rows=evaluate(load_pool(OUT/"maps.npz"),radio(r),draw=DRAWS,motor_policy=motor)
    temp=dest.with_suffix(".tmp")
    write_csv(temp,rows)
    temp.replace(dest)


def compare(learned,base):
    diff=learned-base
    n,m=diff.shape
    _,ws,wm=bootstrap_weights(1,n,m)
    sample=((diff@wm)*ws).sum(axis=0)
    lo,hi=np.percentile(sample,[100*.05/12,100*(1-.05/12)])
    return dict(mean=float(diff.mean()),low99167=float(lo),high99167=float(hi),
                positive_seeds=int((diff.mean(1)>0).sum()))


def analysis(write=False):
    inputs=json.loads((OUT/"seal.json").read_text())["files"]
    if any(file_sha(p)!=v for p,v in inputs.items()):
        raise ValueError("Changed frontier study inputs")
    specs=selected()
    maps=maps_for_test()
    ids=[digest(g) for g in maps]
    means=[]; contrasts=[]; checks={}
    for r in ("hand","transfer"):
        group={}
        for (seed,method) in specs:
            path=OUT/"episodes"/r/method/f"{seed}.csv"
            with path.open(newline="") as f:
                rows=list(csv.DictReader(f))
            if [row["map_hash"] for row in rows]!=ids:
                raise ValueError("Map ordering mismatch")
            a=np.array([[float(row[k]) for k in METRICS] for row in rows])
            for j,row in enumerate(rows):
                np.testing.assert_allclose(a[j,:2]/[int(row["target"]),int(row["total_pois"])],a[j,2:4],rtol=0,atol=1e-12)
                if int(float(row["sends"]))>64 or int(row["map"])!=j:
                    raise ValueError("Invalid mission")
            group.setdefault(method,[]).append(a)
            checks[path.as_posix()]=file_sha(path)
        for method,rows in group.items():
            group[method]=np.array(rows)
            means.extend(dict(radio=r,method=method,metric=k,mean=float(group[method][...,j].mean())) for j,k in enumerate(METRICS))
        for base in ("hand_scorer","old_frontier","sham","initial"):
            for j,k in enumerate(METRICS[:4]):
                contrasts.append(dict(radio=r,comparison="learned_minus_"+base,metric=k,
                                      **compare(group["learned"][...,j],group[base][...,j])))
    for name,rows in (("means.csv",means),("contrasts.csv",contrasts)):
        if write:
            write_csv(OUT/name,rows)
        else:
            with (OUT/name).open(newline="") as f:
                archived=list(csv.DictReader(f))
            assert len(rows)==len(archived)
            for actual,old in zip(rows,archived):
                for k,v in actual.items():
                    if isinstance(v,str):
                        assert old[k]==v
                    else:
                        np.testing.assert_allclose(float(old[k]),v,rtol=1e-10,atol=1e-9)
    immutable(OUT/"verified.json",dict(episodes=len(checks)*len(maps),hashes=checks,seal=file_sha(OUT/"seal.json")))
    print("Verified survey",len(checks)*len(maps),"end-of-mission outcomes",flush=True)


def work(arg):
    return hand() if arg is None else fit(arg)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("train","seal","test","analyze","verify"))
    ap.add_argument("--workers",type=int,default=6)
    a=ap.parse_args()
    for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[e]="1"
    OUT.mkdir(parents=True,exist_ok=True)
    if a.action=="train":
        with ProcessPoolExecutor(a.workers) as jobs:
            list(jobs.map(work,[None,*SEEDS]))
    elif a.action in ("seal","test"):
        specs=selected()
        maps_for_test()
        paths=[Path(p) for p in SOURCES]+[OUT/"map_ids.json",OUT/"maps.npz",*sorted((OUT/"fit").rglob("*.npz")),*sorted((OUT/"fit").rglob("*.json"))]
        for dependency,sha in json.loads(Path(SOURCES[4]).read_text())["inputs"].items():
            if file_sha(dependency)!=sha:
                raise ValueError(f"Changed original motor or radio: {dependency}")
        immutable(OUT/"seal.json",dict(files={p.as_posix():file_sha(p) for p in paths},seeds=list(SEEDS),split=SPLIT))
        if a.action=="test":
            with ProcessPoolExecutor(a.workers) as jobs:
                list(jobs.map(observe,[(r,s,m,v) for r in ("hand","transfer") for (s,m),v in specs.items()]))
    elif a.action in ("analyze","verify"):
        analysis(a.action=="analyze")


if __name__=="__main__":
    main()
