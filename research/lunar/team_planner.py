"""Persistent private waypoint navigation for the three-rover shared-radio mission."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes as ct
from functools import lru_cache
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import uuid
import weakref

import numpy as np

from .maps import digest, load_pool
from . import slot_hand as hand

ROOT=Path("results/ship/planner")
PARAMETERS=("method","partition","radius","sector","travel","spacing","sweep_fraction","scan",
            "return_factor","return_reserve","lifetime","grid")
BASE=dict(zip(PARAMETERS,(1,4,4,4.,1.5,7,.65,8,1.6,18,40,3)))
MEASURES=("objective","coverage","poi_coverage","unique_cells","unique_pois","seen","overlap","coverage_auc",
          "failed_forward","attempted_forward","relay_cells")


def params(**changes):
    if set(changes)-set(BASE):
        raise ValueError("Unknown planner parameter")
    p={**BASE,**changes}
    counts=("method","partition","radius","spacing","scan","return_reserve","lifetime","grid")
    if (not np.isfinite(list(p.values())).all() or p["method"] not in (0,1,2,3)
            or any(int(p[k])!=p[k] for k in counts)
            or not -1<=p["partition"]<=4 or not 1<=p["radius"]<=12 or not 1<=p["grid"]<=12
            or not 1<=p["spacing"]<=48 or p["lifetime"]<1 or not 0<=p["sweep_fraction"]<=1
            or p["scan"]<0 or p["return_factor"]<0 or p["return_reserve"]<0):
        raise ValueError("Invalid planner settings")
    return p


def controls():
    return dict(closest=params(method=0),unpartitioned=params(partition=0),sector=params(),
                sweep=params(method=2))


def fixed_sweep():
    return params(method=3,partition=4,spacing=8,scan=0,sweep_fraction=1.)


@lru_cache(maxsize=1)
def _library():
    native=Path(__file__).resolve().parents[1]/"native"
    sources=[native/n for n in ("sim.cpp","features.cpp","team_planner.cpp")]
    cxx=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not cxx:raise RuntimeError("A C++17 compiler is required")
    flags=["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    key=hashlib.sha256(repr((cxx,os.stat(cxx).st_mtime_ns,flags,platform.uname())).encode())
    for path in (*sources,native/"bridge.cpp",native/"sim.hpp",native/"features.hpp"):
        key.update(path.read_bytes())
    base=Path(tempfile.gettempdir())/"lunar-marl-native"/key.hexdigest()[:24]
    base.mkdir(parents=True,exist_ok=True)
    path=base/("team_planner.dll" if os.name=="nt" else "libteam_planner.so")
    if not path.is_file():
        tmp=base/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([cxx,*flags,*map(str,sources),"-o",str(tmp)],check=True)
            try:tmp.replace(path)
            except PermissionError:
                if not path.exists():raise
        finally:tmp.unlink(missing_ok=True)
    lib=ct.CDLL(str(path)); ptr=ct.c_void_p
    for name,args,typ in (("planner_create",[ct.c_int,ct.POINTER(ptr)],ct.c_int),
                          ("planner_destroy",[ptr],None),("planner_motor",[ptr,ptr,ptr,ptr],ct.c_int),
                          ("lm_error",[],ct.c_char_p)):
        f=getattr(lib,name);f.argtypes=args;f.restype=typ
    return lib


class Motor:
    def __init__(self, settings):
        choices=[settings] if isinstance(settings,dict) else settings
        self.config=np.array([[p[k] for k in PARAMETERS] for s in choices for p in [params(**s)]],np.float32)
        self.watched=None
        self.release=None
        self.lib=_library()

    def motor(self,env,local,mask,u):
        if self.watched is None or self.watched() is not env:
            if self.release:self.release()
            n=env.batch_size
            if env.team_size!=3 or len(self.config) not in (1,n):
                raise ValueError("Each mission lane needs one planner configuration and three rovers")
            self.watched=weakref.ref(env)
            self.values=np.ascontiguousarray(np.broadcast_to(self.config,(n,len(PARAMETERS))))
            self.ptr=ct.c_void_p()
            if self.lib.planner_create(n,ct.byref(self.ptr)):
                raise ValueError(self.lib.lm_error().decode())
            self.release=weakref.finalize(self,self.lib.planner_destroy,self.ptr)
        out=np.empty((env.batch_size,3),np.int32)
        if self.lib.planner_motor(env._active(),self.ptr,self.values.ctypes.data,out.ctypes.data):
            raise ValueError(self.lib.lm_error().decode())
        return out


def load_motor(choice="selected"):
    if isinstance(choice,str):
        if choice in ("selected","structured","outcome_tuned","no_roles"):
            choice=load_selected(choice)
        elif choice=="fixed_sweep":
            choice=fixed_sweep()
        else:
            choice=controls()[choice]
    return Motor(choice)


def load_selected(name="selected"):
    path=ROOT/"selected.json"
    if hand._hash(path)!=(ROOT/"selected.sha256").read_text().strip():
        raise ValueError("Planner selection differs from the frozen record")
    return json.loads(path.read_text())["policies"][name]


def bank():
    choices=dict(controls())
    for part,r,sc,dist,scan in product((3,4),(3,5),(2.5,7.),(.8,2.4),(0,7,13)):
        choices[f"d{len(choices):03d}"]=params(partition=part,radius=r,sector=sc,travel=dist,scan=scan)
    for part,space,fraction,scan in product((3,4),(5,8,11),(.45,.85),(0,9)):
        choices[f"s{len(choices):03d}"]=params(method=2,partition=part,spacing=space,sweep_fraction=fraction,scan=scan)
    return choices


@lru_cache(maxsize=2)
def _pool(name):return load_pool(Path("data")/f"{name}64.npz")


def _evaluate(job):
    from .slot_mission import evaluate
    name,ids,choices=job
    maps=_pool(name)
    repeat_ids=np.tile(ids,len(choices))
    motor=Motor([s for _,s in choices for _ in ids])
    rows=evaluate(maps[repeat_ids],hand.HandPolicy(hand.load_selected()["joint"]),motor_policy=motor,
                  map_ids=repeat_ids,batch=len(repeat_ids),draw=331711)
    return [dict(candidate=choices[j//len(ids)][0],**r) for j,r in enumerate(rows)]


def panel(pool_name,ids,choices,workers):
    entries=list(choices.items())
    count=max(1,64//len(ids))
    tasks=[(pool_name,list(ids),entries[i:i+count]) for i in range(0,len(entries),count)]
    if workers==1:
        chunks=map(_evaluate,tasks)
        return [r for c in chunks for r in c]
    with ProcessPoolExecutor(workers,initializer=hand._worker_setup) as ex:
        return [r for c in ex.map(_evaluate,tasks) for r in c]


def summarize(choices,rows):
    return sorted([dict(candidate=k,**{m:float(np.mean([r[m] for r in rows if r["candidate"]==k]))
                for m in MEASURES}) for k in choices],key=lambda x:(-x["objective"],x["candidate"]))


def train_ids():
    return np.random.default_rng(410519).choice(len(_pool("train")),size=16,replace=False)


def _record(stage,choices,rows):
    hand._write(ROOT/f"{stage}_settings.json",choices)
    hand._csv(ROOT/f"{stage}_episodes.csv",rows)
    scores=summarize(choices,rows)
    hand._csv(ROOT/f"{stage}_scores.csv",scores)
    print(stage,[(r["candidate"],round(r["objective"],4)) for r in scores[:6]],flush=True)
    return scores


def development(workers):
    ROOT.mkdir(parents=True,exist_ok=True)
    choices=bank()
    rows=panel("train",train_ids(),choices,workers)
    _record("train",choices,rows)


CEM_SEEDS=(17,43,71)
CEM_KEYS=("spacing","sweep_fraction","radius","sector","travel","return_factor","return_reserve","lifetime")
LOWER=np.array([4,.25,2,.25,.25,.8,5,15])
UPPER=np.array([13,1.,8,12.,4.,2.4,36,80])
INITIAL_SCALE=np.array([2,.18,1.35,2.5,.65,.24,5.,13])


def _decode(vector,base):
    values=np.clip(vector,LOWER,UPPER).tolist()
    for i in (0,2,6,7):values[i]=int(round(values[i]))
    return params(**{**base,**dict(zip(CEM_KEYS,values))})


def _cem_seed(args):
    seed,base,reserved=args
    rng=np.random.default_rng(np.random.SeedSequence([531183,seed]))
    available=np.setdiff1d(np.arange(1024),np.r_[reserved,train_ids()])
    center=np.array([base[k] for k in CEM_KEYS]);scale=INITIAL_SCALE.copy()
    finalists={}
    dossier=[]
    directory=ROOT/"cem"/str(seed);directory.mkdir(parents=True,exist_ok=True)
    for gen in range(5):
        eps=rng.normal(size=(6,len(CEM_KEYS)))
        population=np.clip(np.vstack([center,center+eps*scale,center-eps*scale]),LOWER,UPPER)
        choices={f"g{gen}p{j:02d}":_decode(vector,base) for j,vector in enumerate(population)}
        ids=rng.choice(available,16,replace=False)
        rows=panel("train",ids,choices,1)
        scores=summarize(choices,rows)
        ranking=[int(r["candidate"].split("p")[1]) for r in scores]
        elites=population[ranking[:4]]
        center=.35*center+.65*elites.mean(0)
        scale=np.maximum(.2*INITIAL_SCALE,.35*scale+.65*elites.std(0))
        finalists[f"ce{seed}g{gen}best"]=choices[scores[0]["candidate"]]
        finalists[f"ce{seed}g{gen}center"]=_decode(center,base)
        dossier.append(dict(generation=gen,ids=ids.tolist(),settings=choices,scores=scores,ranking=ranking,
                            next_center=center.tolist(),next_scale=scale.tolist()))
        hand._csv(directory/f"generation{gen}.csv",rows)
    rows=panel("train",reserved,finalists,1)
    score=summarize(finalists,rows)
    winner=score[0]["candidate"]
    hand._write(directory/"fit.json",dict(seed=seed,generations=dossier,reserved_ids=list(map(int,reserved)),
                finalists=finalists,final_scores=score,winner=winner,settings=finalists[winner]))
    hand._csv(directory/"reserved_train.csv",rows)
    print("Evolutionary fit",seed,winner,score[0]["objective"],flush=True)


def fit(workers):
    with (ROOT/"train_scores.csv").open(newline="") as f:best=next(csv.DictReader(f))["candidate"]
    base=json.loads((ROOT/"train_settings.json").read_text())[best]
    reserved=np.random.default_rng(532101).choice(np.setdiff1d(np.arange(1024),train_ids()),48,replace=False)
    with ProcessPoolExecutor(min(workers,3),initializer=hand._worker_setup) as ex:
        list(ex.map(_cem_seed,[(seed,base,reserved) for seed in CEM_SEEDS]))


def validate(workers):
    if (ROOT/"selected.sha256").exists():raise FileExistsError("The planner is sealed")
    options=dict(controls())
    options["fixed_sweep"]=fixed_sweep()
    for file in sorted(ROOT.glob("train*_scores.csv")):
        all_settings=json.loads(file.with_name(file.name.replace("_scores.csv","_settings.json")).read_text())
        with file.open(newline="") as f: scores=list(csv.DictReader(f))
        for r in scores[:10]:
            name=r["candidate"];options[name]=all_settings[name]
    evolved=[]
    for seed in CEM_SEEDS:
        learned=json.loads((ROOT/"cem"/str(seed)/"fit.json").read_text())
        name=learned["winner"];options[name]=learned["settings"];evolved.append(name)
    rows=panel("val",np.arange(48),options,workers)
    scores=summarize(options,rows)
    winner=scores[0]["candidate"]
    structured=next(r["candidate"] for r in scores if r["candidate"] not in evolved)
    best_evolved=next(r["candidate"] for r in scores if r["candidate"] in evolved)
    settings=options[winner]
    options["no_roles"]=dict(settings,partition=-1)
    rows.extend(panel("val",np.arange(48),{"no_roles":options["no_roles"]},workers))
    scores=_record("validation",options,rows)
    selected_score=next(r for r in scores if r["candidate"]==winner)
    inputs={p.as_posix():hand._hash(p) for p in (Path("native/team_planner.cpp"),Path("lunar/team_planner.py"))}
    names=dict(selected=winner,structured=structured,outcome_tuned=best_evolved,no_roles="no_roles",
               fixed_sweep="fixed_sweep",closest="closest")
    record=dict(winner=winner,settings=settings,validation=selected_score,controls=controls(),names=names,
                policies={key:options[name] for key,name in names.items()},
                train_digest=digest(_pool("train")),val_digest=digest(_pool("val")),train_screen_ids=train_ids().tolist(),
                radio=hand.load_selected()["joint"]["id"],source=inputs,
                selection="Highest mean final lander target and POI fraction on original 48 validation terrains. No_roles is the post-selection removal of roles from the winner and does not compete.",
                evidence={p.relative_to(ROOT).as_posix():hand._hash(p) for p in ROOT.rglob("*")
                          if p.suffix in (".csv",".json") and p.name!="selected.json"})
    hand._write(ROOT/"selected.json",record)
    (ROOT/"selected.sha256").write_bytes((hand._hash(ROOT/"selected.json")+"\n").encode())


def verify():
    chosen=load_selected()
    record=json.loads((ROOT/"selected.json").read_text())
    for p,sha in record["source"].items():
        if hand._hash(Path(p))!=sha:raise ValueError(f"Planner implementation differs: {p}")
    for p,sha in record["evidence"].items():
        if hand._hash(ROOT/p)!=sha:raise ValueError(f"Planner evidence differs: {p}")
    with (ROOT/"validation_episodes.csv").open(newline="") as f:
        raw=list(csv.DictReader(f))
    options=json.loads((ROOT/"validation_settings.json").read_text())
    rows=[dict(r,**{k:float(r[k]) for k in MEASURES}) for r in raw]
    for n in options:
        if sorted(int(r["map"]) for r in rows if r["candidate"]==n)!=list(range(48)):
            raise ValueError("Incomplete held-validation candidates")
    ranked=summarize(options,rows)
    top=next(r for r in ranked if r["candidate"]!="no_roles")
    if top!=record["validation"] or chosen!=options[top["candidate"]]:
        raise ValueError("Validation choice disagrees")
    return record["names"]

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("train","fit","validate","verify"))
    parser.add_argument("--workers",type=int,default=4,choices=range(1,5))
    args=parser.parse_args()
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
    if args.command=="verify":print(verify())
    else:{"train":development,"fit":fit,"validate":validate}[args.command](args.workers)
