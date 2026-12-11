"""Fit and validate decentralized next-best-view navigation in the 512-tick mission."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
import weakref

import numpy as np

from .decision_experiment import file_sha
from .maps import load_pool
from .slot_learn import write_json
from .slot_mission import evaluate
from .slot_study import radio


OUT=Path("results/ship/learning")
TRAIN,VAL=Path("data/train64.npz"),Path("data/val64.npz")
FIELDS=("objective","coverage","poi_coverage","unique_cells","unique_pois","seen","coverage_auc","overlap")
TERMS=("search_depth","commit_ticks","gain_denominator","travel_price","stripe_weight",
       "peer_separation","outward_weight","macro_unknown","heading_penalty","frontier_terminal_ticks")
VIEW=np.array([5,5,5.,1.,0.,0.,0.,0.,0.,72.])
LOW=np.array([2,1,1.,.15,-2.,-2.,-2.,-2.,-2.,0.])
HIGH=np.array([13,20,16.,4.5,5.,4.,4.,6.,5.,260.])
SPREAD=np.array([1.5,2.8,2.,.65,1.05,.85,.85,1.1,.70,38.])
SEEDS=(185,317,509,683)
DRAW=882113
LATE_TERMS=("late_commit","late_price","late_stripes","late_peers","late_outward","late_macro")
LATE_COLUMNS=(1,3,4,5,6,7)
LATE_LIMIT=np.array([8.,2.4,4.,3.,4.,5.])
SEARCH_SCALE=np.r_[SPREAD,[2.2,.45,.9,.75,.85,1.1]]
GEN,POP,MAPS,ELITE=9,18,36,5


def as_vector(w):
    v=np.asarray(w,dtype=float)
    return np.r_[v,np.zeros(len(LATE_TERMS))] if len(v)==len(TERMS) else v


def bound(v):
    return np.clip(v,np.r_[LOW,-LATE_LIMIT],np.r_[HIGH,LATE_LIMIT])


@lru_cache(maxsize=1)
def library():
    native=Path(__file__).resolve().parents[1]/"native"
    src=[native/name for name in ("sim.cpp","features.cpp","ship_learning.cpp")]
    compiler=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not compiler:raise RuntimeError("A C++17 compiler is required")
    flags=["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    key=hashlib.sha256(repr((compiler,os.stat(compiler).st_mtime_ns,flags,platform.uname())).encode())
    for p in src+[native/n for n in ("bridge.cpp","sim.hpp","features.hpp")]:
        key.update(p.read_bytes())
    d=Path(tempfile.gettempdir())/"lunar-marl-native"/key.hexdigest()[:24]
    d.mkdir(parents=True,exist_ok=True)
    target=d/("ship_router.dll" if os.name=="nt" else "ship_router.so")
    if not target.exists():
        temp=d/(uuid.uuid4().hex+target.suffix)
        try:
            subprocess.run([compiler,*flags,*map(str,src),"-o",str(temp)],check=True)
            try: temp.replace(target)
            except PermissionError:
                if not target.is_file():raise
        finally:temp.unlink(missing_ok=True)
    lib=ct.CDLL(str(target));ptr=ct.c_void_p
    for name,signature,result in (("ship_router_create",[ct.c_int,ct.POINTER(ptr)],ct.c_int),
            ("ship_router_destroy",[ptr],None),("ship_router_motor",[ptr,ptr,ptr,ptr],ct.c_int),("lm_error",[],ct.c_char_p)):
        func=getattr(lib,name);func.argtypes=signature;func.restype=result
    return lib


class Motor:
    def __init__(self,weights):
        self.weights=np.atleast_2d(np.asarray(weights,np.float32));self.env=None;self.release=None
        if self.weights.shape[1] not in (len(TERMS),len(TERMS)+len(LATE_TERMS)):
            raise ValueError("Invalid navigation vector dimensions")
        head=self.weights[:,:len(TERMS)]
        if not np.isfinite(self.weights).all() or np.any(head<LOW-1e-5) or np.any(head>HIGH+1e-5):
            raise ValueError("Invalid next-best-view navigation weights")
        self.adaptive=self.weights.shape[1]>len(TERMS) and np.any(self.weights[:,len(TERMS):]!=0)

    def motor(self,env,local,mask,u):
        lib=library()
        if self.env is None or self.env() is not env:
            if self.release is not None:self.release()
            self.ptr=ct.c_void_p()
            if lib.ship_router_create(env.batch_size,ct.byref(self.ptr)):raise ValueError(lib.lm_error().decode())
            self.release=weakref.finalize(self,lib.ship_router_destroy,self.ptr)
            self.env=weakref.ref(env)
            self.base=np.broadcast_to(self.weights[:,:len(TERMS)],(env.batch_size,len(TERMS)))
            self.params=np.ascontiguousarray(self.base).copy()
        if self.adaptive:
            phase=np.clip((local[:,0,72:73]-.32)/.43,0.,1.)
            self.params[:,LATE_COLUMNS]=np.clip(self.base[:,LATE_COLUMNS]+phase*self.weights[:,len(TERMS):],
                                                LOW[list(LATE_COLUMNS)],HIGH[list(LATE_COLUMNS)])
        out=np.empty((env.batch_size,3),np.int32)
        if lib.ship_router_motor(env._active(),self.ptr,self.params.ctypes.data,out.ctypes.data):
            raise ValueError(lib.lm_error().decode())
        return out


def hand_bank():
    bank={"view":VIEW.copy()}
    for name,extra in {
        "nearest":[0,0,0,0,0],"strips":[2,0,0,0,0],"space":[0,1.4,0,0,0],
        "outward":[.8,.7,.9,.6,0],"patches":[.4,0,0,2.4,.4],
        "balanced":[1.4,.8,.4,1.2,.3],"near_contact":[1,.5,-.7,1,.3]}.items():
        for depth,keep,price in ((3,3,1.6),(5,5,1.),(8,7,.65)):
            for terminal in (32.,96.,160.):
                v=np.array([depth,keep,5,price,*extra,terminal])
                bank[f"{name}_{depth}_{int(terminal)}"]=v
    for source in ("balanced_5_96","strips_5_32","outward_5_96","patches_8_96",
                   "space_3_96","near_contact_8_96"):
        for stage,tail in (("release_stripes",[1,-.3,-1.5,0,0,1.]),
                           ("homeward",[1,0,-1.2,-.5,-1.7,1.]),
                           ("clear_patches",[-1,-.4,-.5,-.3,-.7,2.])):
            bank[source+"_"+stage]=np.r_[bank[source],tail]
    return {name:as_vector(v) for name,v in bank.items()}


def load_motor(name):
    if name=="view": return Motor(VIEW)
    if name in hand_bank():return Motor(hand_bank()[name])
    if name in ("learned","sham","hand"):
        return Motor(json.loads((OUT/"selected.json").read_text())["weights"][name])
    raise ValueError(name)


def evaluate_vectors(maps,ids,vectors,chunk=3):
    out=[]
    for a in range(0,len(vectors),chunk):
        batch=np.asarray(vectors[a:a+chunk])
        lanes=np.tile(ids,len(batch))
        rows=evaluate(maps[lanes],radio("hand"),draw=DRAW,map_ids=lanes,batch=len(lanes),
                      motor_policy=Motor(np.repeat(batch,len(ids),axis=0)))
        if [r["map"] for r in rows]!=lanes.tolist():raise ValueError("Simulator reordered candidate lanes")
        out.extend(np.array([[r[k] for k in FIELDS] for r in rows]).reshape(len(batch),len(ids),len(FIELDS)))
    return np.array(out)


@lru_cache(maxsize=2)
def pool(path):
    return load_pool(path)


def split():
    ids=np.random.default_rng(193771).permutation(1024)
    return ids[:64],ids[:832],ids[832:]


def protocol():
    screen,train,select=split()
    path=OUT/"protocol.json"
    p=dict(mission="Three private rovers, 64x64, 512 primitive ticks, one shared broadcast every eight steps. Frozen handwritten radio h252 for all navigation policies.",
           endpoints=FIELDS,reward="Mean of terminal unique lander target and POI fractions",
           optimizer="Four matched learned/sham restarts. Initial search distribution derived from top four different fixed candidates on a 64-map training screen. Paired perturbations, maps, and compute. Learned ranks use terminal objective; sham ranks are iid permutations. Earlier candidate wins ties.",
           local_features=TERMS,late_features=LATE_TERMS,late_schedule="Linear ramp from 32% to 75% of the public mission clock.",
           parameters=dict(generations=GEN,population=POP,train_maps=MAPS,elites=ELITE,seeds=SEEDS),
           outer_selection="Screen all fixed templates on 64 training maps, retain 12 distinct best plus the plain view. Reward-ranked and sham search each advance the best and center every third generation of each fit. Rank all retained vectors within each family on the identical 192 permanently reserved original training maps; select a single deployment per family. Original 48-map validation is reported after selection for these fixed policies.",
           screen_ids=screen.tolist(),fit_ids=train.tolist(),selection_ids=select.tolist(),draw=DRAW,
           terrain_sha={p.as_posix():file_sha(p) for p in (TRAIN,VAL)},hand_bank={k:v.tolist() for k,v in hand_bank().items()})
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(p)):raise ValueError("Changed study design")
    else:write_json(path,p)


def block_eval(task):
    path,ids,choices=task
    return evaluate_vectors(pool(path),ids,choices,chunk=len(choices))


def parallel_eval(ex,path,ids,choices,chunk=3):
    blocks=[(path,ids,choices[a:a+chunk]) for a in range(0,len(choices),chunk)]
    return np.concatenate(list(ex.map(block_eval,blocks)))


def distinct_rank(means,scores):
    seen=set();out=[]
    for j in np.argsort(-means,kind="stable"):
        value=np.ascontiguousarray(scores[j]).tobytes()
        if value not in seen:
            seen.add(value);out.append(int(j))
    return out


def screen_hand(ex):
    path=OUT/"screen.npz"
    if path.exists():return
    ids=split()[0];bank=hand_bank();names=list(bank);weights=np.array(list(bank.values()))
    result=parallel_eval(ex,TRAIN,ids,weights)
    rank=distinct_rank(result[:,:,0].mean(1),result[:,:,:5])
    np.savez_compressed(path,names=names,weights=weights,score=result,ids=ids,rank=rank)
    print("Finished 64-map template screen.",flush=True)


def train(seed):
    out=OUT/str(seed);out.mkdir(exist_ok=True)
    if (out/"fit.json").exists():return
    index=SEEDS.index(seed)
    with np.load(OUT/"screen.npz") as hand:
        base=hand["weights"][hand["rank"][index]].copy();prior=str(hand["names"][hand["rank"][index]])
    rng=np.random.default_rng(np.random.SeedSequence([472331,seed]))
    noise=np.random.default_rng(np.random.SeedSequence([583391,seed]))
    methods=("learned","sham");center={m:base.copy() for m in methods};best={m:base.copy() for m in methods}
    scales={m:SEARCH_SCALE.copy() for m in methods};advanced={m:[] for m in methods}
    start=time.perf_counter()
    for g in range(GEN):
        ids=rng.choice(split()[1],MAPS,replace=False)
        eps=rng.standard_normal(((POP-2)//2,len(base)))
        for m in methods:
            pop=bound(np.vstack((center[m],best[m],center[m]+eps*scales[m],center[m]-eps*scales[m])))
            results=evaluate_vectors(pool(TRAIN),ids,pop)
            rank=np.argsort(-results[:,:,0].mean(1),kind="stable") if m=="learned" else noise.permutation(POP)
            elite=pop[rank[:ELITE]];best[m]=elite[0].copy()
            center[m]=.30*center[m]+.70*elite.mean(0)
            scales[m]=np.maximum(.23*SEARCH_SCALE,.30*scales[m]+.70*elite.std(0))
            if (g+1)%3==0:advanced[m].extend([best[m].tolist(),center[m].tolist()])
            np.savez_compressed(out/f"{m}_{g:02d}.npz",candidate=pop,ids=ids,results=results,rank=rank,
                                center=center[m],spread=scales[m])
        print(f"View search {seed} generation {g+1}/{GEN} ({time.perf_counter()-start:.0f}s)",flush=True)
    write_json(out/"fit.json",dict(seed=seed,prior=prior,initial=base.tolist(),advanced=advanced,seconds=time.perf_counter()-start))


def select(ex):
    maps=split()[2]
    with np.load(OUT/"screen.npz") as h:
        full=list(h["names"]);indices=list(dict.fromkeys([*h["rank"][:12],full.index("view")]))
        candidates={"hand":[(str(full[i]),h["weights"][i]) for i in indices]}
    for kind in ("learned","sham"):
        candidates[kind]=[]
        for seed in SEEDS:
            record=json.loads((OUT/str(seed)/"fit.json").read_text())
            candidates[kind].extend((f"{seed}:{i}",np.array(v)) for i,v in enumerate(record["advanced"][kind]))
    winners={};labels={};selection={}
    for kind,entries in candidates.items():
        vectors=np.stack([c[1] for c in entries]);names=[c[0] for c in entries]
        result=parallel_eval(ex,TRAIN,maps,vectors,chunk=1)
        ix=int(result[:,:,0].mean(1).argmax())
        np.savez_compressed(OUT/f"select_{kind}.npz",ids=maps,labels=names,vectors=vectors,results=result)
        winners[kind]=vectors[ix].tolist();labels[kind]=names[ix]
        selection[kind]=dict(zip(FIELDS,result[ix].mean(0).tolist()))
    path=OUT/"selected.json"
    artifact=dict(weights=winners,names=labels,selection=selection,selection_maps=len(maps),
                  source={p:file_sha(p) for p in ("lunar/ship_learning.py","native/ship_learning.cpp")})
    if path.exists():
        old=json.loads(path.read_text())
        if any(old[k]!=artifact[k] for k in ("weights","names","selection","selection_maps")):
            raise ValueError("Repeated model selection differs from the original frozen deployment")
    write_json(path,artifact)
    print("Single deployable policy per family selected on the 192 internal maps.",flush=True)


def validation():
    from .slot_hybrid import load_motor as original
    maps=pool(VAL);data=[]
    names=("learned","sham","hand","view","original_frontier")
    for name in names:
        model=original(101,"hand_nav") if name=="original_frontier" else load_motor(name)
        rows=evaluate(maps,radio("hand"),draw=DRAW,batch=24,motor_policy=model)
        data.append([[r[k] for k in FIELDS] for r in rows])
    x=np.asarray(data);np.savez_compressed(OUT/"validation.npz",names=names,results=x)
    write_json(OUT/"validation.json",{n:dict(zip(FIELDS,values.mean(0).tolist())) for n,values in zip(names,x)})
    print("Original 48-map validation",[(n,round(v,4)) for n,v in zip(names,x[:,:,0].mean(1))],flush=True)


def verify_feedback():
    with np.load(OUT/"screen.npz") as screen:
        initial=[screen["weights"][j] for j in screen["rank"][:len(SEEDS)]]
        rank=distinct_rank(screen["score"][:,:,0].mean(1),screen["score"][:,:,:5])
        np.testing.assert_array_equal(rank,screen["rank"])
    _,fit_ids,held=split()
    assert not set(fit_ids).intersection(held)
    for base,seed in zip(initial,SEEDS):
        methods=("learned","sham")
        center={m:base.copy() for m in methods};inc={m:base.copy() for m in methods}
        scales={m:SEARCH_SCALE.copy() for m in methods};finals={m:[] for m in methods}
        rng=np.random.default_rng(np.random.SeedSequence([472331,seed]))
        rank_rng=np.random.default_rng(np.random.SeedSequence([583391,seed]))
        for g in range(GEN):
            ids=rng.choice(fit_ids,MAPS,replace=False)
            eps=rng.standard_normal(((POP-2)//2,len(base)))
            for kind in methods:
                with np.load(OUT/str(seed)/f"{kind}_{g:02d}.npz") as log:
                    pop=bound(np.vstack((center[kind],inc[kind],center[kind]+eps*scales[kind],
                                         center[kind]-eps*scales[kind])))
                    np.testing.assert_array_equal(pop,log["candidate"])
                    np.testing.assert_array_equal(ids,log["ids"])
                    outcomes=log["results"]
                    np.testing.assert_allclose(outcomes[:,:,0],outcomes[:,:,1:3].mean(2),rtol=0,atol=1e-12)
                    rank=np.argsort(-outcomes[:,:,0].mean(1),kind="stable") if kind=="learned" else rank_rng.permutation(POP)
                    np.testing.assert_array_equal(rank,log["rank"])
                    elite=pop[rank[:ELITE]];inc[kind]=elite[0].copy()
                    center[kind]=.30*center[kind]+.70*elite.mean(0)
                    scales[kind]=np.maximum(.23*SEARCH_SCALE,.30*scales[kind]+.70*elite.std(0))
                    np.testing.assert_array_equal(center[kind],log["center"])
                    np.testing.assert_array_equal(scales[kind],log["spread"])
                    if (g+1)%3==0:finals[kind].extend([inc[kind].tolist(),center[kind].tolist()])
        assert json.loads((OUT/str(seed)/"fit.json").read_text())["advanced"]==finals


def verify():
    from .slot_hybrid import load_motor as original
    verify_feedback()
    record=json.loads((OUT/"selected.json").read_text())
    if any(file_sha(p)!=v for p,v in record["source"].items()):
        raise ValueError("Model source differs from the selected deployment")
    for m in ("learned","sham","hand"):
        with np.load(OUT/f"select_{m}.npz") as z:
            j=int(z["results"][:,:,0].mean(1).argmax())
            np.testing.assert_array_equal(z["vectors"][j],record["weights"][m])
            assert str(z["labels"][j])==record["names"][m]
    val=pool(VAL);ids=np.array([1,19,37])
    with np.load(OUT/"validation.npz") as z:
        for j,name in enumerate(z["names"]):
            model=original(101,"hand_nav") if name=="original_frontier" else load_motor(name)
            rows=evaluate(val[ids],radio("hand"),draw=DRAW+913,map_ids=ids,batch=1,motor_policy=model)
            np.testing.assert_array_equal([[r[k] for k in FIELDS] for r in rows],z["results"][j,ids])
    print("Selections and all independent validation replays verified.",flush=True)


def evidence():
    # Select one candidate per restart from the same internal map ledger used
    # to select the single deployment. These additional evaluations measure
    # training variability; they cannot change a policy or its selection.
    raw={}
    sel={}
    val=pool(VAL)
    for kind in ("learned","sham"):
        with np.load(OUT/f"select_{kind}.npz") as d:
            labels=list(d["labels"])
            mean=d["results"][:,:,0].mean(1)
            indices=[max((i for i,v in enumerate(labels) if v.startswith(str(s)+":")),
                         key=lambda i:mean[i]) for s in SEEDS]
            vec=d["vectors"][indices]
        raw[kind]=evaluate_vectors(val,np.arange(len(val)),vec,chunk=2)
        sel[kind]=[labels[i] for i in indices]
    with np.load(OUT/"validation.npz") as d:
        single=dict(zip(d["names"],d["results"]))
    np.savez_compressed(OUT/"fit_validation.npz",seeds=SEEDS,learned=raw["learned"],sham=raw["sham"])
    rng=np.random.default_rng(772319)
    map_weights=rng.multinomial(len(val),np.full(len(val),1/len(val)),size=10000)/len(val)
    fit_weights=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=10000)/len(SEEDS)
    reports=[]
    for estimand,diffs in (
            ("single selected deployment",{m:(single["learned"]-single[m])[None,...]
                                           for m in ("hand","sham","view","original_frontier")}),
            ("mean of paired fit selections",{"hand":raw["learned"]-single["hand"],
                                              "sham":raw["learned"]-raw["sham"]})):
        for control,diff in diffs.items():
            for i,key in enumerate(FIELDS[:5]):
                x=diff[...,i]
                fw=fit_weights if len(x)>1 else np.ones((len(map_weights),1))
                boot=((map_weights@x.T)*fw).sum(1)
                low,high=np.percentile(boot,[1.25,98.75])
                reports.append(dict(estimand=estimand,comparison="learned minus "+control,metric=key,
                                    mean=float(x.mean()),low975=float(low),high975=float(high)))
    write_json(OUT/"validation_contrasts.json",dict(
        scope="Original 48-map validation. All candidate and fit indices selected on a different 192-map internal holdback. Intervals are descriptive; 97.5% per endpoint. No fresh confirmation maps evaluated here.",
        fit_seeds=list(SEEDS),per_fit_candidates=sel,per_fit_validation={k:v.mean(1).tolist() for k,v in raw.items()},
        fields=FIELDS,contrasts=reports))
    print("Recorded separate-restart validation contrasts.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("train","select","validate","verify","evidence"))
    p.add_argument("--workers",type=int,choices=range(1,7),default=6)
    args=p.parse_args()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    protocol()
    if args.operation in ("train","select"):
        with ProcessPoolExecutor(args.workers) as ex:
            if args.operation=="train":
                screen_hand(ex)
                list(ex.map(train,SEEDS))
            if args.operation=="select" or not (OUT/"selected.json").exists():select(ex)
        validation();verify()
    elif args.operation=="validate":validation()
    elif args.operation=="evidence":evidence()
    else:verify()


if __name__=="__main__":
    main()
