"""Independently tuned geographic survey hand rules for mixed obstacle densities."""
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

from . import slot_hand as hand
from . import team_planner as planner
from .maps import digest,load_pool,make_map

ROOT=Path("results/ship/dense_hand")
DENSITIES=(.08,.15,.25)
COHORTS={"screen":(340929,24),"development":(340931,48)}
DRAW=340937
METRICS=("objective","coverage","poi_coverage","unique_cells","unique_pois","seen","coverage_auc","overlap")


@lru_cache(maxsize=1)
def _library():
    native=Path(__file__).resolve().parents[1]/"native"
    sources=[native/n for n in ("sim.cpp","features.cpp","ship_dense_hand.cpp")]
    cxx=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not cxx:raise RuntimeError("A C++17 compiler is required")
    flags=["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    key=hashlib.sha256(repr((cxx,os.stat(cxx).st_mtime_ns,flags,platform.uname())).encode())
    for p in (*sources,native/"team_planner.cpp",native/"bridge.cpp",native/"features.hpp",native/"sim.hpp"):
        key.update(p.read_bytes())
    path=Path(tempfile.gettempdir())/"lunar-marl-native"/key.hexdigest()[:24]/(
         "dense_hand.dll" if os.name=="nt" else "libdense_hand.so")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():
        tmp=path.with_name(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([cxx,*flags,*map(str,sources),"-o",str(tmp)],check=True)
            try:tmp.replace(path)
            except PermissionError:
                if not path.exists():raise
        finally:tmp.unlink(missing_ok=True)
    lib=ct.CDLL(str(path));ptr=ct.c_void_p
    for name,arg,ret in (("dense_hand_create",[ct.c_int,ct.POINTER(ptr)],ct.c_int),
                         ("dense_hand_destroy",[ptr],None),("dense_hand_motor",[ptr,ptr,ptr,ptr],ct.c_int),
                         ("lm_error",[],ct.c_char_p)):
        f=getattr(lib,name);f.argtypes=arg;f.restype=ret
    return lib


def rule(dense=None,*,tick=-1,cut=0.,pattern=0,safe=0):
    original=planner.load_selected("structured")
    return dict(base=original,dense=original if dense is None else dense,tick=tick,cut=cut,pattern=pattern,safe=safe)


def encode(spec):
    tick,cut,pattern,safe=(spec[k] for k in ("tick","cut","pattern","safe"))
    if not -1<=tick<=512 or not 0<=cut<=1 or pattern not in (0,1,2) or safe not in (0,1,2):
        raise ValueError("Invalid hand rule")
    return [planner.params(**spec[phase])[k] for phase in ("base","dense") for k in planner.PARAMETERS]+[
            tick,cut,pattern,safe]


class Motor:
    def __init__(self,spec):
        specs=[spec] if isinstance(spec,dict) else spec
        self.rows=np.array([encode(x) for x in specs],np.float32)
        self.watched=None;self.release=None;self.lib=_library()

    def motor(self,env,local,mask,u):
        if self.watched is None or self.watched() is not env:
            if self.release:self.release()
            n=env.batch_size
            if env.team_size!=3 or len(self.rows) not in (1,n):
                raise ValueError("Expected one hand rule per three-rover lane")
            self.values=np.ascontiguousarray(np.broadcast_to(self.rows,(n,28)))
            self.watched=weakref.ref(env)
            self.ptr=ct.c_void_p()
            if self.lib.dense_hand_create(n,ct.byref(self.ptr)):raise ValueError(self.lib.lm_error().decode())
            self.release=weakref.finalize(self,self.lib.dense_hand_destroy,self.ptr)
        out=np.empty((env.batch_size,3),np.int32)
        if self.lib.dense_hand_motor(env._active(),self.ptr,self.values.ctypes.data,out.ctypes.data):
            raise ValueError(self.lib.lm_error().decode())
        return out


def load_motor(name="selected"):
    if name=="static":return Motor(rule())
    if name not in ("selected","dense","strong_static"):raise ValueError("Unknown geographic hand controller")
    p=ROOT/"selected.json"
    if hand._hash(p)!=(ROOT/"selected.sha256").read_text().strip():raise ValueError("Hand selection seal differs")
    return Motor(json.loads(p.read_text())["policies"][name])


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    used=set()
    for name,(seed,each) in COHORTS.items():
        path=ROOT/f"{name}.npz"
        if not path.exists():
            data=[]
            for i,density in enumerate(DENSITIES):
                rng=np.random.default_rng(np.random.SeedSequence([58014900,seed,i]))
                part=[]
                while len(part)<each:
                    g,_=make_map(rng,64,density)
                    if g is not None:part.append(g)
                data.extend(part)
            np.savez_compressed(path,maps=np.stack(data))
        data=load_pool(path);ids=[digest(m) for m in data]
        if len(ids)!=3*each or len(set(ids))!=len(ids) or used.intersection(ids):
            raise ValueError("Invalid or repeated development terrain")
        used.update(ids)
        meta=dict(seed=seed,count=len(data),density_blocks=[dict(density=v,count=each) for v in DENSITIES],
                  sha256=digest(data),ids=ids)
        p=ROOT/f"{name}.json"
        if p.exists() and json.loads(p.read_text())!=meta:raise ValueError("Frozen development terrain changed")
        hand._write(p,meta)


def bank():
    old=planner.load_selected("structured")
    specs={"static":rule(),"simple_sweep":rule(planner.fixed_sweep()),
           "reference_trained":rule(planner.load_selected("outcome_tuned"))}
    def put(label,change,pattern,safe):
        specs[f"{label}{len(specs):03d}"]=rule({**old,**change},pattern=pattern,safe=safe)
    profiles=((0,0,36),(1,0,48),(2,1,36),(0,2,60))
    for pitch,finish,(back,reserve),(pattern,safe,lifetime) in product(
            (5,7,9),(.64,.84,.99),((1.15,10),(1.6,20),(2.05,30)),profiles):
        put("s",dict(spacing=pitch,sweep_fraction=finish,return_factor=back,return_reserve=reserve,
                     lifetime=lifetime),pattern,safe)
    for pitch,finish,(radius,sector),pattern,safe in product(
            (6,8),(.76,.94),((3,6.),(5,3.)),(0,1,2),(0,1)):
        put("h",dict(spacing=pitch,sweep_fraction=finish,radius=radius,sector=sector,
                     return_factor=1.35,return_reserve=14),pattern,safe)
    return specs


@lru_cache(maxsize=2)
def pool(name):return load_pool(ROOT/f"{name}.npz")


def _chunk(job):
    from .slot_mission import evaluate
    name,ids,choices=job
    repeated=np.tile(ids,len(choices))
    model=Motor([spec for _,spec in choices for _ in ids])
    radio=hand.HandPolicy(hand.load_selected()["joint"])
    rows=evaluate(pool(name)[repeated],radio,motor_policy=model,map_ids=repeated,batch=len(repeated),draw=DRAW)
    each=COHORTS[name][1]
    return [dict(candidate=choices[k//len(ids)][0],density=DENSITIES[r["map"]//each],**r) for k,r in enumerate(rows)]


def panel(pool_name,choices,workers):
    entries=list(choices.items());n=len(pool(pool_name));jobs=[]
    for start in range(0,n,24):
        ids=np.arange(start,min(start+24,n))
        for a in range(0,len(entries),3):jobs.append((pool_name,ids,entries[a:a+3]))
    with ProcessPoolExecutor(workers,initializer=hand._worker_setup) as ex:
        rows=[r for group in ex.map(_chunk,jobs) for r in group]
    return sorted(rows,key=lambda r:(r["candidate"],r["map"]))


def scores(rows):
    grouped={}
    for r in rows: grouped.setdefault(r["candidate"],[]).append(r)
    result=[]
    for key,sub in grouped.items():
        record=dict(candidate=key,**{k:float(np.mean([r[k] for r in sub])) for k in METRICS})
        for i,d in enumerate(DENSITIES):
            for k in METRICS[:3]: record[f"{k}_{i}"]=float(np.mean([r[k] for r in sub if r["density"]==d]))
        result.append(record)
    return sorted(result,key=lambda r:(-r["objective"],r["candidate"]))


def rank(rows,metric):
    return [r["candidate"] for r in sorted(rows,key=lambda r:(-r[metric],r["candidate"]))
            if r["candidate"]!="reference_trained"]


def advance(settings,screen):
    names={"static","reference_trained","simple_sweep"}
    for measure in ("objective","objective_0","objective_1","objective_2","coverage_2","poi_coverage_2"):
        names.update(rank(screen,measure)[:5])
    options={n:settings[n] for n in sorted(names)}
    # Each specialist starts with exactly the previous hand rule. Each rover
    # independently commits to its dense variant once, on its own observations.
    dense=rank(screen,"objective_2")[:5]
    for key,tick,cut in product(dense,(24,56,96),(.14,.18,.22)):
        options[f"a_{key}_{tick}_{int(100*cut)}"]={**settings[key],"tick":tick,"cut":cut}
    return options


def tune(workers):
    if (ROOT/"selected.sha256").exists():raise FileExistsError("Geographic hand comparison already frozen")
    prepare();settings=bank()
    protocol=dict(cohorts=COHORTS,densities=DENSITIES,draw=DRAW,radio="h252",
          information="One classification at fixed tick. Estimate obstacle fraction as (own known hazards + 4.8)/(own known cells + 32). No true density or other rover estimates are used.",
          patterns={"0":"Original centered survey markers","1":"Outside stripes and row ends approach sector edges",
                    "2":"Edge-adjusted stripes with shorter six-cell marker steps"},
          safe={"0":"Original clock versus Manhattan lander distance","1":"Private known path and turns to confirmed contact, floored at half Manhattan",
                "2":"Same private contact route, floored at full Manhattan"},
          selection="Top five per screen endpoint/density plus controls; adaptive variants of top five dense rules. Mixed deployment uses equally weighted final target/POI fractions over all three densities. Dedicated dense deployment uses dense-only final target/POI fractions.",
          candidates=settings)
    hand._write(ROOT/"protocol.json",protocol)
    before=panel("screen",settings,workers);sr=scores(before)
    hand._csv(ROOT/"screen_episodes.csv",before);hand._csv(ROOT/"screen_scores.csv",sr)
    opts=advance(settings,sr);hand._write(ROOT/"finalists.json",opts)
    print(f"{len(settings)} grid settings, {len(opts)} finalists",flush=True)
    final=panel("development",opts,workers);fr=scores(final)
    hand._csv(ROOT/"development_episodes.csv",final);hand._csv(ROOT/"development_scores.csv",fr)
    chosen=dict(selected=rank(fr,"objective")[0],dense=rank(fr,"objective_2")[0],
                strong_static=rank([r for r in fr if opts[r["candidate"]]["tick"]==-1],"objective")[0],static="static")
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in (".csv",".json",".npz")]
    files += [Path("lunar/ship_dense_hand.py"),Path("native/ship_dense_hand.cpp"),
              Path("native/team_planner.cpp"),Path("results/ship/planner/selected.json")]
    record=dict(names=chosen,policies={k:opts[v] for k,v in chosen.items()},
                validation={k:next(r for r in fr if r["candidate"]==v) for k,v in chosen.items()},
                sha256={p.as_posix():(hashlib.sha256(p.read_bytes()).hexdigest() if p.suffix==".npz" else hand._hash(p)) for p in files})
    hand._write(ROOT/"selected.json",record)
    (ROOT/"selected.sha256").write_bytes((hand._hash(ROOT/"selected.json")+"\n").encode())
    print(chosen,flush=True)


def verify():
    p=ROOT/"selected.json";load_motor()
    record=json.loads(p.read_text());opts=json.loads((ROOT/"finalists.json").read_text())
    for f,want in record["sha256"].items():
        path=Path(f);actual=hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix==".npz" else hand._hash(path)
        if actual!=want:raise ValueError(f"Geographic hand evidence differs: {f}")
    with (ROOT/"development_episodes.csv").open(newline="") as f:
        data=[dict(r,**{k:float(r[k]) for k in (*METRICS,"density")}) for r in csv.DictReader(f)]
    for n in opts:
        if [int(r["map"]) for r in data if r["candidate"]==n]!=list(range(len(pool("development")))):
            raise ValueError("Unpaired development candidate")
    fr=scores(data)
    for name,m in (("selected","objective"),("dense","objective_2"),("strong_static","objective")):
        subset=fr if name!="strong_static" else [r for r in fr if opts[r["candidate"]]["tick"]==-1]
        if rank(subset,m)[0]!=record["names"][name]:raise ValueError("Hand winner differs")
    return record["names"]


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("tune","verify"));ap.add_argument("--workers",type=int,choices=range(1,5),default=4)
    a=ap.parse_args()
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
    if a.action=="tune":tune(a.workers)
    else:print(verify())
