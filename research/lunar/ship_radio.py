"""Private packet receipts and one-bit schedulers for frontier-driven rover missions."""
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
import uuid

import numpy as np

from .decision_experiment import file_sha, json_write
from .evaluate import write_csv
from .maps import load_pool
from .slot_mission import PAIR, evaluate


OUT = Path("results/ship/radio")
TRAIN, VALID = Path("data/train64.npz"), Path("data/val64.npz")
SEEDS = (193, 337, 563)
FIELDS = ("objective", "unique_cells", "unique_pois", "coverage", "poi_coverage", "coverage_auc",
          "relay_cells", "sends", "contested", "bit_one", "requester_wins")
PARAM = ("science", "relay", "fresh", "contact_scarcity", "log2_early", "log2_late",
         "low", "high", "deadline_fade", "not_heard_boost")
LOW = np.array([0,0,0,-.6,2,2,.005,.7,0,-.5])
HIGH = np.array([1,1.5,1,3.,11,11,1.5,5.,1,2.])
SPREAD = np.array([.25,.35,.4,.65,1.9,1.9,.24,.8,.35,.55])
OLD = ("h063","h252","fork","residual","transfer")


@lru_cache(maxsize=1)
def _library():
    root=Path(__file__).resolve().parents[1]/"native"
    files=[root/s for s in ("ship_radio_bridge.cpp","sim.cpp","features.cpp")]
    cxx=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if cxx is None:
        raise RuntimeError("C++17 compiler required")
    flags=["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    h=hashlib.sha256(repr((cxx,os.stat(cxx).st_mtime_ns,flags,platform.uname())).encode())
    for p in [*files,root/"bridge.cpp",root/"sim.hpp",root/"features.hpp"]:
        h.update(p.read_bytes())
    d=Path(tempfile.gettempdir())/"lunar-marl-native"/h.hexdigest()[:24]
    d.mkdir(exist_ok=True,parents=True)
    path=d/("packet.dll" if os.name=="nt" else "libpacket.so")
    if not path.exists():
        temp=d/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([cxx,*flags,*map(str,files),"-o",str(temp)],check=True)
            try:
                temp.replace(path)
            except PermissionError:
                if not path.is_file():
                    raise
        finally:
            temp.unlink(missing_ok=True)
    lib=ct.CDLL(str(path))
    lib.ship_packet_views.argtypes=[ct.c_void_p]*7
    lib.ship_packet_views.restype=ct.c_int
    lib.lm_error.argtypes=[]
    lib.lm_error.restype=ct.c_char_p
    return lib


def _views(env):
    words=(env._side**2+63)//64
    maps=[np.empty((env.batch_size,3,words),np.uint64) for _ in range(3)]
    radios=[np.empty((env.batch_size,3,3),np.bool_) for _ in range(2)]
    last=np.empty((env.batch_size,3),np.int32)
    lib=_library()
    if lib.ship_packet_views(env._active(),*(a.ctypes.data for a in [*maps,*radios,last])):
        raise ValueError(lib.lm_error().decode())
    return *maps,*radios,last


class PacketMemory:
    """Receiver-local history. A remote packet enters only with a real, audible SEND."""
    def __init__(self):
        self.prev=None

    def at_slot(self, env, t):
        packet,pending,points,links,certified,last=_views(env)
        n,team,words=packet.shape
        if self.prev is None:
            self.heard=np.zeros((n,team,team,words),np.uint64)
            self.forwarded=np.zeros_like(packet)
            self.certified=np.zeros_like(packet)
        else:
            old_t,old_packet,old_links,old_cert=self.prev
            if t-old_t!=env.period:
                raise ValueError("Call observe at every scheduled slot of the same batch")
            for source in range(team):
                sent=last[:,source]==old_t+1
                peers=old_links[:,source].any(axis=1)
                self.forwarded[sent & peers,source] |= old_packet[sent & peers,source]
                for rx in range(team):
                    heard=sent & old_links[:,rx,source]
                    self.heard[heard,rx,source] |= old_packet[heard,source]
                    proved=heard & old_cert[:,rx,source]
                    self.certified[proved,rx] |= old_packet[proved,source]
        self.prev=t,packet,links,certified
        plausible=pending & ~self.certified
        # A packet previously heard from a given neighbor identifies a subset of
        # its knowledge. Missing from that old map is only a novelty estimate.
        might_need=np.zeros_like(plausible)
        for peer in range(team):
            might_need |= (plausible & ~self.heard[:,:,peer]) * links[:,:,peer,None]
        fresh=might_need & ~self.forwarded
        never_heard=plausible & ~np.bitwise_or.reduce(self.heard,axis=2)
        def size(bits):
            return np.bitwise_count(bits).sum(axis=2)
        return np.stack([size(mask) for cells in (plausible,might_need,fresh,never_heard)
                         for mask in (cells,cells & points)],axis=-1)


class ReceiptRadio:
    """Each role sees only its private ledger statistics, contact and mission clock."""
    def __init__(self,vectors):
        self.vectors=np.asarray(vectors,dtype=float)
        if self.vectors.shape[-1]!=len(PARAM) or self.vectors.ndim not in (1,2):
            raise ValueError("Unexpected receipt scheduler weights")
        self.memory=None

    def observe(self,env,local,t):
        if t==0 or self.memory is None:
            self.memory=PacketMemory()
        if (t+1)%env.period==0:
            self.extra=self.memory.at_slot(env,t)
            self.req,self.holder=PAIR[(t//env.period)%6]

    def _score(self,context,x,role):
        v=self.vectors if self.vectors.ndim==2 else self.vectors[None]
        science,relay,novelty,scarcity,early,late,low,high,fade,boost=v.T
        vals=self.extra[:,role].astype(float)
        loads=(1-science[:,None])*vals[:,::2]+17*science[:,None]*vals[:,1::2]
        possible,neighbor,fresh,never_heard=loads.T
        direct=possible*(1+scarcity*(1-x[:,4]))*(1+boost*never_heard/(24+possible))
        forward=relay*((1-novelty)*neighbor+novelty*fresh)*(1-fade*np.clip(4*x[:,6]-3,0,1))
        score=np.where(x[:,2]>.5,direct,forward)
        return score/np.exp2(np.where(context,late,early)),low,high

    def encode(self,context,private):
        score,_,_=self._score(context,private,self.req)
        return (score>=1).astype(np.uint8)

    def grant(self,context,private,bit):
        score,low,high=self._score(context,private,self.holder)
        return score<np.where(bit,high,low)


def old_radio(name):
    if name.startswith("h"):
        from .slot_hand import HandPolicy, bank
        return HandPolicy(bank()[int(name[1:])])
    from .slot_study import radio
    return radio(name)


def load_radio(name="selected"):
    """Return a fresh stateful policy. Names include selected, learned, hand and earlier rules."""
    if name in OLD:
        return old_radio(name)
    selection=json.loads((OUT/"selection.json").read_text())
    key=selection["choices"].get(name,name)
    if key in OLD:
        return old_radio(key)
    return ReceiptRadio(selection["vectors"][key])


class Q2048:
    def motor(self,env,local,mask,u):
        a=env.heuristic(2048)
        tick=np.rint(local[:,:,72]*env.horizon).astype(np.int32)
        return np.where(a==3,tick%2,a).astype(np.int32)


class _ObservedMotor:
    def __init__(self,policy):
        self.policy=policy
        self.motor_policy=Q2048()
        self.tick=0

    def motor(self,env,local,mask,u):
        if hasattr(self.policy,"observe"):
            self.policy.observe(env,local,self.tick)
        self.tick+=1
        return self.motor_policy.motor(env,local,mask,u)


def missions(maps,ids,policy):
    return evaluate(maps,policy,map_ids=ids,batch=len(ids),motor_policy=_ObservedMotor(policy),draw=331711)


def hand_rules():
    rules={}
    for load in (.25,.65):
        for relay in (.15,.65):
            for novelty in (.25,1.):
                for cut in (48,144,320):
                    v=[load,relay,novelty,0.,np.log2(cut),np.log2(cut),.25,2.,.5,0.]
                    rules[f"hand_{len(rules):02d}"]=v
    return rules


def outcomes(pool,ids,vectors):
    output=[]
    for start in range(0,len(vectors),4):
        block=vectors[start:start+4]
        repeated=np.tile(ids,len(block))
        p=ReceiptRadio(np.repeat(np.asarray(block,float),len(ids),axis=0))
        rows=missions(pool[repeated],repeated,p)
        output.extend(np.array([[r[k] for k in FIELDS] for r in rows]).reshape(len(block),len(ids),-1))
    return np.array(output)


def fit(seed):
    dest=OUT/"fit"/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"finalists.npz").is_file():
        return
    train=load_pool(TRAIN)
    rng=np.random.default_rng(seed*637+814561)
    center=np.array([.4,.42,.65,.35,7.2,7.3,.3,2.1,.45,.2])
    center=np.clip(center+rng.normal(size=len(PARAM))*.25*SPREAD,LOW,HIGH)
    scale=SPREAD.copy()
    best=center.copy()
    finalists=[]
    for g in range(7):
        ids=rng.choice(len(train),16,replace=False)
        noise=rng.normal(size=(6,len(PARAM)))*scale
        pop=np.clip(np.vstack((center,best,center+noise,center-noise)),LOW,HIGH)
        episode=outcomes(train,ids,pop)
        rank=np.argsort(-episode[:,:,0].mean(1),kind="stable")
        elite=pop[rank[:4]]
        best=elite[0].copy()
        center=.35*center+.65*elite.mean(0)
        scale=np.maximum(.18*SPREAD,.4*scale+.6*elite.std(0))
        finalists.extend([best.copy(),center.copy()])
        np.savez_compressed(dest/f"round{g}.npz",ids=ids,vectors=pop,outcomes=episode,rank=rank)
    np.savez_compressed(dest/"finalists.npz",vectors=np.array(finalists))
    print("Fitted packet scheduler",seed,flush=True)


def validation(task):
    labels,vectors=task
    maps=load_pool(VALID)
    ids=np.arange(len(maps))
    if vectors is None:
        return [dict(name=labels[0],map=r["map"],**{k:r[k] for k in FIELDS})
                for r in missions(maps,ids,old_radio(labels[0]))]
    data=outcomes(maps,ids,vectors)
    return [dict(name=label,map=int(m),**dict(zip(FIELDS,x))) for label,rows in zip(labels,data)
            for m,x in zip(ids,rows)]


def run(workers):
    OUT.mkdir(exist_ok=True,parents=True)
    plan=dict(fit="7 generations of paired symmetric cross-entropy policy search, 14 candidates per generation, 16 training maps, 3 seeds, terminal joint reward",
              seeds=SEEDS,navigator="canonical Q2048, alternate turns on a SEND motor proposal",horizon=512,period=8,
              param=PARAM,hand_count=len(hand_rules()),train=file_sha(TRAIN),validation=file_sha(VALID),
              score="final equal-weight unique cell and unique POI fractions",selection="Highest validation joint mean; first label wins ties. Retain best new learned and hand option separately.")
    p=OUT/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(plan)):
        raise ValueError("Radio search plan changed")
    json_write(p,plan)
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(fit,SEEDS))
        choices=hand_rules()
        for seed in SEEDS:
            with np.load(OUT/"fit"/str(seed)/"finalists.npz") as z:
                choices.update({f"learn_{seed}_{i:02d}":v.tolist() for i,v in enumerate(z["vectors"])})
        tasks=[([k],None) for k in OLD]
        labels=list(choices)
        tasks += [(labels[i:i+3],[choices[k] for k in labels[i:i+3]]) for i in range(0,len(labels),3)]
        raw=[r for batch in ex.map(validation,tasks) for r in batch]
    write_csv(OUT/"validation_episodes.csv",raw)
    names=[*OLD,*choices]
    scores=[dict(name=k,**{f:float(np.mean([r[f] for r in raw if r["name"]==k])) for f in FIELDS}) for k in names]
    write_csv(OUT/"validation_scores.csv",scores)
    def winner(group):
        return max((r for r in scores if r["name"] in group),key=lambda r:r["objective"])["name"]
    winners=dict(selected=winner(names),learned=winner([k for k in names if k.startswith("learn_")]),
                 hand=winner([k for k in names if k.startswith("hand_")]))
    json_write(OUT/"selection.json",dict(choices=winners,vectors={k:choices[k] for k in set(winners.values()) if k in choices},
               source=file_sha(__file__),native=file_sha("native/ship_radio_bridge.cpp"),
               scores=file_sha(OUT/"validation_scores.csv"),episodes=file_sha(OUT/"validation_episodes.csv")))
    print(winners,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if not 1<=a.workers<=4:
        raise ValueError("Use at most four workers")
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k]="1"
    run(a.workers)
