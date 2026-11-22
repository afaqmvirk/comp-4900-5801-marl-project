"""Private persistent upload option, original Q2048 exploration, and hand-rule selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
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

from . import slot_hand
from .maps import digest, load_pool

ROOT = Path("results/slot/banking/hand")
VALID = Path("data/val64.npz")
DRAW = 331711
FEATURES = ("remaining","route_steps","route_ticks","pending","pending_poi","direct","peer","away",
            "ack_age","recent_direct","known_fraction","next_invite","committed")
NEVER = {"kind":"never"}
MEASURES = ("objective","coverage","poi_coverage","unique_cells","unique_pois")


@lru_cache(maxsize=1)
def _library():
    native = Path(__file__).resolve().parents[1]/"native"
    sources = [native/n for n in ("sim.cpp","features.cpp","slot_banking_bridge.cpp")]
    compiler = shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    flags = ["-std=c++17","-O3","-march=native","-DNDEBUG","-shared",
             "-static" if os.name=="nt" else "-fPIC"]
    key = hashlib.sha256(repr((compiler,os.stat(compiler).st_mtime_ns,flags,platform.uname())).encode())
    for path in (*sources,native/"bridge.cpp",native/"sim.hpp",native/"features.hpp"):
        key.update(path.read_bytes())
    cache = Path(tempfile.gettempdir())/"lunar-marl-native"/key.hexdigest()[:24]
    cache.mkdir(parents=True,exist_ok=True)
    path = cache/("banking.dll" if os.name=="nt" else "libbanking.so")
    if not path.is_file():
        temp = cache/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([compiler,*flags,*map(str,sources),"-o",str(temp)],check=True)
            try:
                temp.replace(path)
            except PermissionError:
                if not path.is_file():
                    raise
        finally:
            temp.unlink(missing_ok=True)
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    for name,args,rt in (("banking_create",[ct.c_int,ct.c_int,ct.POINTER(ptr)],ct.c_int),
                         ("banking_destroy",[ptr],None),("banking_observe",[ptr,ptr,ptr],ct.c_int),
                         ("banking_motor",[ptr,ptr,ptr,ptr],ct.c_int),("banking_counts",[ptr,ptr],None),
                         ("lm_error",[],ct.c_char_p)):
        f=getattr(lib,name); f.argtypes=args; f.restype=rt
    return lib


class _Memory:
    def __init__(self, env):
        self.env=weakref.ref(env)
        self.lib=_library()
        self.ptr=ct.c_void_p()
        self.check(self.lib.banking_create(env.batch_size,getattr(env,"period",8),ct.byref(self.ptr)))
        self.release=weakref.finalize(self,self.lib.banking_destroy,self.ptr)
        self.x=np.empty((env.batch_size,3,len(FEATURES)),np.float32)

    def check(self,code):
        if code:
            raise ValueError(self.lib.lm_error().decode(errors="replace"))


class BankMotor:
    """A selector sees thirteen private/public summaries and one paired action draw.

    A rover may initiate a trip at t=0,4,8,... if it has personally unacknowledged
    targets and a reachable radio waypoint. The full breadth-first route uses
    only privately mapped passable cells and prior personal contact locations
    (or a known passable cardinal neighbor of the lander). The option remains
    active through peer transmissions, new contacts and threshold reversals.
    Only growth of the rover's own uplink acknowledgement releases its commitment.
    The original slotted Q2048 motor controls all other ticks.
    """
    def __init__(self, selector):
        self.selector=selector
        self._memory=None

    def observe(self, env):
        if env.team_size!=3:
            raise ValueError("Banking requires three physical rovers")
        if self._memory is None or self._memory.env() is not env:
            self._memory=_Memory(env)
        m=self._memory
        m.check(m.lib.banking_observe(env._active(),m.ptr,m.x.ctypes.data))
        return m.x

    def motor(self, env, local, mask, u):
        x=self.observe(env)
        request=np.asarray(self.selector(x,u))
        if request.shape!=x.shape[:-1]:
            raise ValueError("Expected one banking decision per rover")
        if request.dtype!=bool and not np.isin(request,[0,1]).all():
            raise ValueError("Banking decisions must be binary")
        request=np.ascontiguousarray(request,dtype=np.uint8)
        out=np.empty(request.shape,np.int32)
        m=self._memory
        m.check(m.lib.banking_motor(env._active(),m.ptr,request.ctypes.data,out.ctypes.data))
        return out

    def counts(self):
        """Trip starts, committed motor ticks, and observed acknowledged trips per rover.

        The observation at the next tick registers an ACK. Call observe on the
        terminal environment to count a successful last-tick upload as well.
        """
        m=self._memory
        out=np.empty((*m.x.shape[:-1],3),np.int32)
        m.lib.banking_counts(m.ptr,out.ctypes.data)
        return out


PARAMS=("reserve","cost","invite","minimum","science","cargo_clock","away_clock","scarce_clock","windfall")


def spec(reserve=16.,cost=1.5,invite=1.,minimum=1.,science=0.,cargo_clock=0.,away_clock=0.,
         scarce_clock=0.,windfall=0.,group="deadline"):
    return dict(kind="thresholds",group=group,**{k:float(v) for k,v in
                zip(PARAMS,(reserve,cost,invite,minimum,science,cargo_clock,away_clock,scarce_clock,windfall))})


class HandRule:
    def __init__(self, choice, repeats=None):
        specs=[choice] if repeats is None else [s for s in choice for _ in range(repeats)]
        self.never=np.asarray([s["kind"]=="never" for s in specs])[:,None]
        default=spec()
        self.p={k:np.asarray([s.get(k,default[k]) for s in specs])[:,None] for k in PARAMS}

    def margins(self,x):
        """Signed available ticks and target-equivalent payload above cutoffs."""
        p=self.p
        cargo=x[...,3]+17*p["science"]*x[...,4]
        ticks=(p["reserve"]+p["cost"]*x[...,2]+p["invite"]*x[...,11]
               +p["cargo_clock"]*np.minimum(cargo/128,3.)
               +p["away_clock"]*np.minimum(x[...,7],80.)+p["scarce_clock"]*(1.-x[...,9])-x[...,0])
        ticks=np.where(p["windfall"]>0,np.maximum(ticks,(cargo-p["windfall"])/4.),ticks)
        return np.where(self.never,-1e6,ticks), cargo-p["minimum"]

    def __call__(self,x,u=None):
        a,b=self.margins(x)
        return (a>=0)&(b>=0)


def hand_bank():
    bank=[NEVER]
    for reserve,cost,minimum in product((0,8,16,32,64,96,160),(0.,1.,2.,3.),(1,64,240)):
        bank.append(spec(reserve=reserve,cost=cost,minimum=minimum))
    for reserve,cost,minimum in product((8,24,64),(.75,2.),(16,128)):
        for group,extras in (
                ("science",dict(science=1.,cargo_clock=16)),
                ("cargo",dict(science=.5,cargo_clock=32)),
                ("long_contact_gap",dict(away_clock=.6,scarce_clock=32)),
                ("recent_contact",dict(away_clock=-.4,scarce_clock=-16)),
                ("next_invitation",dict(invite=2.,science=.5)),
                ("joint_signals",dict(invite=1.5,science=.5,cargo_clock=24,away_clock=.35,scarce_clock=16))):
            bank.append(spec(reserve=reserve,cost=cost,minimum=minimum,group=group,**extras))
    for reserve,minimum,windfall,science in product((8,24),(16,96),(256,512,1024),(0.,.5)):
        bank.append(spec(reserve=reserve,minimum=minimum,windfall=windfall,science=science,group="windfall"))
    for threshold,science in product((48,96,192,384,768,1536),(0.,.5)):
        bank.append(spec(reserve=512,cost=0,invite=0,minimum=threshold,science=science,group="payload_only"))
    return [{**p,"id":f"b{i:03d}"} for i,p in enumerate(bank)]


def _eval(group):
    from .slot_mission import evaluate
    maps=load_pool(VALID)
    ids=np.tile(np.arange(len(maps)),len(group))
    fixed_radio=slot_hand.HandPolicy(slot_hand.load_selected()["joint"])
    model=BankMotor(HandRule(group,repeats=len(maps)))
    rows=evaluate(maps[ids],fixed_radio,map_ids=ids,draw=DRAW,batch=len(ids),motor_policy=model)
    return [dict(id=group[j//len(maps)]["id"],**row) for j,row in enumerate(rows)]


def tune(workers=4):
    if workers not in range(1,5):
        raise ValueError("Use one to four workers")
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/"selected.sha256").exists():
        raise FileExistsError("The hand bank is sealed")
    bank=hand_bank()
    source=Path("native/slot_banking_bridge.cpp")
    protocol=dict(pool=VALID.as_posix(),pool_sha256=digest(load_pool(VALID)),radio="h252",
                  radio_sha256=(slot_hand.ROOT/"selected.sha256").read_text().strip(),
                  draw=DRAW,horizon=512,period=8,relative_frontier_q=2048,decision_period=4,
                  ranking="All candidates on all 48 validation maps; mean final joint fraction, then candidate ID",
                  source_hashes={p.as_posix():slot_hand._hash(p) for p in (Path("lunar/slot_banking.py"),source)},
                  candidates=bank)
    slot_hand._write(ROOT/"protocol.json",protocol)
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"
    groups=[bank[i:i+2] for i in range(0,len(bank),2)]
    with ProcessPoolExecutor(workers,initializer=slot_hand._worker_setup) as executor:
        rows=[r for batch in executor.map(_eval,groups) for r in batch]
    scores=[]
    for s in bank:
        values=[r for r in rows if r["id"]==s["id"]]
        if [r["map"] for r in values]!=list(range(48)):
            raise ValueError("Missing hand validation mission")
        scores.append(dict(id=s["id"],**{k:float(np.mean([r[k] for r in values])) for k in MEASURES}))
    scores.sort(key=lambda r:(-r["objective"],r["id"]))
    slot_hand._csv(ROOT/"validation_episodes.csv",rows)
    slot_hand._csv(ROOT/"validation_scores.csv",scores)
    winners={k:max(bank,key=lambda s:next(r[k] for r in scores if r["id"]==s["id"])) for k in MEASURES[:3]}
    slot_hand._write(ROOT/"selected.json",dict(candidates=len(bank),missions=len(rows),selected=winners,
                     metrics={k:next(r for r in scores if r["id"]==p["id"]) for k,p in winners.items()},
                     files={n:slot_hand._hash(ROOT/n) for n in ("protocol.json","validation_scores.csv","validation_episodes.csv")}))
    (ROOT/"selected.sha256").write_bytes((slot_hand._hash(ROOT/"selected.json")+"\n").encode())
    print(json.dumps(scores[:3],indent=2),flush=True)


def load_hand(endpoint="objective"):
    path=ROOT/"selected.json"
    if slot_hand._hash(path)!=(ROOT/"selected.sha256").read_text().strip():
        raise ValueError("Hand banking selection seal differs")
    record=json.loads(path.read_text())
    return record["selected"][endpoint]


def verify():
    import csv
    record=json.loads((ROOT/"selected.json").read_text())
    protocol=json.loads((ROOT/"protocol.json").read_text())
    if protocol["candidates"]!=hand_bank() or digest(load_pool(VALID))!=protocol["pool_sha256"]:
        raise ValueError("Hand registry or validation terrains differ")
    for name,expected in {**record["files"],**protocol["source_hashes"]}.items():
        path=Path(name) if "/" in name else ROOT/name
        if slot_hand._hash(path)!=expected:
            raise ValueError(f"Recorded dependency differs: {path}")
    with (ROOT/"validation_episodes.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    for endpoint in MEASURES[:3]:
        scores={}
        for s in hand_bank():
            sub=[r for r in rows if r["id"]==s["id"]]
            if [int(r["map"]) for r in sub]!=list(range(48)):
                raise ValueError("Incomplete validation episodes")
            scores[s["id"]]=np.mean([float(r[endpoint]) for r in sub])
        chosen=load_hand(endpoint)
        if chosen["id"]!=max(scores,key=scores.get) or scores[chosen["id"]]!=record["metrics"][endpoint][endpoint]:
            raise ValueError("Hand validation winner disagrees")
    return load_hand()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("tune","verify"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.action=="tune":
        tune(args.workers)
    else:
        print(verify())
