"""Fit geographic role adjustments to an already selected three-rover sweep planner."""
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
import weakref

import numpy as np

from .decision_experiment import file_sha
from .maps import load_pool
from .ship_learning import FIELDS
from .slot_learn import write_json
from .slot_mission import evaluate
from .slot_study import radio
from . import team_planner as team


OUT=Path("results/ship/roles")
TRAIN,VAL=Path("data/train64.npz"),Path("data/val64.npz")
SEEDS=(223,373,541,739)
AXES=("spacing","sweep_fraction","return_factor","return_reserve","radius","travel","lifetime","scan")
SCALE=np.array([1.35,.12,.32,6.,1.1,.5,8.,1.])
LOW=np.array([4,.28,.5,0,2,.3,15,0])
HIGH=np.array([13,1.,2.7,40,8,4.5,80,24])
ZERO=np.zeros((3,len(AXES)))
MODES=("learned","sham")
BLOCKS=((0,),(1,),(2,),(0,1,2),(1,2),(0,1,2),(0,1,2))
POP,MAPS,ELITE,DRAW=19,24,5,914227


@lru_cache(maxsize=1)
def common():
    p=team.load_selected()
    if p["method"]!=2 or p["partition"]!=4 or p["scan"]!=0:
        raise ValueError("Role extension expects the frozen three-region common sweep")
    return p


def decode(vec):
    a=common()
    x=np.asarray(vec,dtype=float).reshape(3,len(AXES))
    values=np.clip(np.array([a[k] for k in AXES])+x*SCALE,LOW,HIGH)
    output=[]
    for i,row in enumerate(values):
        overrides=dict(zip(AXES,row.tolist()))
        for k in ("spacing","return_reserve","radius","lifetime"):
            overrides[k]=int(round(overrides[k]))
        # A threshold of 24 counts only a completely unmapped forward cone;
        # the common setting zero disables discretionary scans.
        overrides["scan"]=0 if x[i,-1]<=.15 else max(7,round(24-4*x[i,-1]))
        chosen=team.params(**{**a,**overrides})
        output.append([chosen[k] for k in team.PARAMETERS])
    return np.array(output,np.float32)


@lru_cache(maxsize=1)
def library():
    native=Path(__file__).resolve().parents[1]/"native"
    src=[native/p for p in ("sim.cpp","features.cpp","ship_roles.cpp")]
    cxx=shutil.which(os.environ.get("CXX","g++")) or shutil.which("clang++")
    if not cxx:raise RuntimeError("A C++17 compiler is required")
    flags=["-std=c++17","-O3","-march=native","-DNDEBUG","-shared","-static" if os.name=="nt" else "-fPIC"]
    hasher=hashlib.sha256(repr((cxx,os.stat(cxx).st_mtime_ns,flags,platform.uname())).encode())
    for p in src+[native/p for p in ("team_planner.cpp","bridge.cpp","sim.hpp","features.hpp")]:
        hasher.update(p.read_bytes())
    folder=Path(tempfile.gettempdir())/"lunar-marl-native"/hasher.hexdigest()[:24]
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/("ship_roles.dll" if os.name=="nt" else "libship_roles.so")
    if not path.exists():
        temp=folder/(uuid.uuid4().hex+path.suffix)
        try:
            subprocess.run([cxx,*flags,*map(str,src),"-o",str(temp)],check=True)
            try:temp.replace(path)
            except PermissionError:
                if not path.is_file():raise
        finally:temp.unlink(missing_ok=True)
    lib=ct.CDLL(str(path));ptr=ct.c_void_p
    for name,args,r in (("planner_create",[ct.c_int,ct.POINTER(ptr)],ct.c_int),
                        ("planner_destroy",[ptr],None),("ship_roles_motor",[ptr]*4,ct.c_int),("lm_error",[],ct.c_char_p)):
        f=getattr(lib,name);f.argtypes=args;f.restype=r
    return lib


class RoleMotor:
    """Settings are ordered by nearer square, farther square, then long strip."""
    def __init__(self,configuration):
        cfg=np.asarray(configuration,np.float32)
        self.cfg=cfg[None,...] if cfg.ndim==2 else cfg
        if self.cfg.ndim!=3 or self.cfg.shape[1:]!=(3,len(team.PARAMETERS)) or not np.isfinite(self.cfg).all():
            raise ValueError("Expected one configuration per geographic role")
        self.env=None;self.release=None;self.lib=library()

    def motor(self,env,local,mask,u):
        if self.env is None or self.env() is not env:
            if self.release is not None:self.release()
            if len(self.cfg) not in (1,env.batch_size):raise ValueError("Role configuration batch mismatch")
            self.params=np.ascontiguousarray(np.broadcast_to(self.cfg,(env.batch_size,3,len(team.PARAMETERS))))
            self.env=weakref.ref(env);self.ptr=ct.c_void_p()
            if self.lib.planner_create(env.batch_size,ct.byref(self.ptr)):raise ValueError(self.lib.lm_error().decode())
            self.release=weakref.finalize(self,self.lib.planner_destroy,self.ptr)
        out=np.empty((env.batch_size,3),np.int32)
        if self.lib.ship_roles_motor(env._active(),self.ptr,self.params.ctypes.data,out.ctypes.data):
            raise ValueError(self.lib.lm_error().decode())
        return out


def load_motor(name):
    if name=="common":return RoleMotor(decode(ZERO))
    if name not in ("hand","learned","sham"):raise ValueError(name)
    selected=json.loads((OUT/"selected.json").read_text())
    return RoleMotor(selected["settings"][name])


def hand_bank():
    bank={"common":ZERO.copy()}
    for name,spacing in {"strip_dense":[0,0,-1], "strip_wide":[0,0,1.5],
            "near_dense":[-1.,.9,.3],"far_dense":[.8,-1.,.5],
            "outer_wide":[-.5,1.5,1.5],"central_wide":[1.,-.6,-.6]}.items():
        for phase,adjust in (("constant",[0,0,0]),("outer_long",[-.7,.65,.65]),("outer_short",[.5,-.7,-.7])):
            for back,returns in (("equal",[0,0,0]),("adjusted",[-.5,.7,.35])):
                x=ZERO.copy();x[:,0]=spacing;x[:,1]=adjust;x[:,2]=returns;x[:,3]=returns
                bank[f"{name}_{phase}_{back}"]=x
    return bank


def split():
    order=np.random.default_rng(238199).permutation(1024)
    return order[:192],order[192:288]


@lru_cache(maxsize=2)
def pool(path):return load_pool(path)


def outcomes(path,ids,vectors,chunk=3):
    values=[]
    for i in range(0,len(vectors),chunk):
        block=np.array([decode(v) for v in vectors[i:i+chunk]])
        g=np.tile(ids,len(block))
        rows=evaluate(pool(path)[g],radio("hand"),draw=DRAW,map_ids=g,batch=len(g),
                      motor_policy=RoleMotor(np.repeat(block,len(ids),axis=0)))
        if not np.array_equal(g,[r["map"] for r in rows]):raise ValueError("Reordered role candidates")
        values.extend(np.array([[r[k] for k in FIELDS] for r in rows]).reshape(len(block),len(ids),len(FIELDS)))
    return np.asarray(values)


def plan():
    train,holdout=split()
    p=dict(base=common(),role_order=["nearer square","farther square","long strip"],
           public_mapping="Twice-Manhattan distance from public lander to the two square centers; rover 0 takes the nearer rank on ties. Rover 2 owns the long strip.",
           task="Same h252 scheduler; identical native private waypoint routing. Only numeric parameters for each role can change.",
           role_axes=AXES,scales=SCALE.tolist(),fit_ids=train.tolist(),reserved_ids=holdout.tolist(),
           validation="All 48 original validation maps. No new terrain.",
           fitting=dict(seeds=SEEDS,active_role_blocks=BLOCKS,maps=MAPS,population=POP,elites=ELITE,
                        reward="Equal average of terminal area and POI delivery fractions",
                        controls="Exact common winner included, 36 hand role adjustments, paired stochastic optimization with real terminal scores versus random elite permutations.",
                        selection="Per independent fit advance the top three distinct mission signatures among seven generation winners and seven updated means on 96 reserved original training maps. Hand advances up to twelve distinct candidates. Add common policy to each family; average the three 48-map-equivalent sets (96 reserve + 48 original validation) to select one policy per family. Earlier candidate wins ties."),
           hand_candidates={n:v.tolist() for n,v in hand_bank().items()},
           sources={p.as_posix():file_sha(p) for p in (Path("native/team_planner.cpp"),Path("native/ship_roles.cpp"),
                    Path("lunar/team_planner.py"),Path("lunar/ship_roles.py"),team.ROOT/"selected.json",TRAIN,VAL)})
    path=OUT/"protocol.json"
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(p)):raise ValueError("Changed frozen role protocol")
    else:write_json(path,p)


def train(seed):
    dest=OUT/str(seed);dest.mkdir(parents=True,exist_ok=True)
    if (dest/"finalists.npz").is_file():return
    rng=np.random.default_rng(np.random.SeedSequence([814925,seed]))
    sham_rng=np.random.default_rng(np.random.SeedSequence([221919,seed]))
    center={m:ZERO.copy() for m in MODES};scale={m:np.ones_like(ZERO) for m in MODES}
    inc={m:ZERO.copy() for m in MODES};promoted={m:[] for m in MODES}
    for j,role_ids in enumerate(BLOCKS):
        role=list(role_ids)
        ids=rng.choice(split()[0],MAPS,replace=False)
        eps=np.zeros(((POP-3)//2,*ZERO.shape))
        eps[:,role,:]=rng.standard_normal((len(eps),len(role),len(AXES)))
        for m in MODES:
            pop=np.clip(np.concatenate([center[m][None],inc[m][None],ZERO[None],
                    center[m]+scale[m]*eps,center[m]-scale[m]*eps]),-3.,3.)
            report=outcomes(TRAIN,ids,pop)
            rank=np.argsort(-report[:,:,0].mean(1),kind="stable") if m=="learned" else sham_rng.permutation(POP)
            elite=pop[rank[:ELITE]];inc[m]=elite[0].copy()
            center[m]=.35*center[m]+.65*elite.mean(0)
            scale[m][role]=np.maximum(.25,.35*scale[m][role]+.65*elite[:,role].std(0))
            promoted[m].extend([inc[m].copy(),center[m].copy()])
            np.savez_compressed(dest/f"{m}_{j}.npz",ids=ids,pop=pop,rank=rank,outcomes=report,
                                next_center=center[m],scale=scale[m])
        print(f"Role fit {seed} block {j+1}/{len(BLOCKS)}",flush=True)
    np.savez_compressed(dest/"finalists.npz",**promoted)


def eval_block(job):
    path,ids,vectors=job
    return outcomes(path,ids,vectors,chunk=len(vectors))


def panel(ex,path,ids,vectors):
    return np.concatenate(list(ex.map(eval_block,[(path,ids,vectors[i:i+2]) for i in range(0,len(vectors),2)])))


def top_unique(result,limit,indices):
    seen=set();top=[]
    for i in sorted(indices,key=lambda j:(-result[j,:,0].mean(),j)):
        sig=np.ascontiguousarray(result[i,:,:5]).tobytes()
        if sig not in seen:
            top.append(i);seen.add(sig)
            if len(top)==limit:break
    return top


def select(ex):
    reserved=split()[1];ids=np.arange(48);weights={};meta={};reports={}
    for m in ("hand","learned","sham"):
        if m=="hand":
            bank=hand_bank();names=list(bank);vectors=np.stack(list(bank.values()))
        else:
            names=["common"];vec=[ZERO.copy()]
            for s in SEEDS:
                with np.load(OUT/str(s)/"finalists.npz") as z:
                    names.extend(f"{s}:{j}" for j in range(len(z[m])));vec.extend(z[m])
            vectors=np.stack(vec)
        reserve=panel(ex,TRAIN,reserved,vectors)
        if m=="hand":chosen=top_unique(reserve,12,range(1,len(vectors)))
        else:
            chosen=[]
            for s in SEEDS:
                group=[j for j,n in enumerate(names) if n.startswith(str(s)+":")]
                chosen.extend(top_unique(reserve,3,group))
        final=[0,*chosen]
        validation=panel(ex,VAL,ids,vectors[final])
        all_rows=np.concatenate((reserve[final],validation),axis=1)
        best=int(all_rows[:,:,0].mean(1).argmax())
        settings=decode(vectors[final[best]])
        weights[m]=settings.tolist();meta[m]=dict(name=names[final[best]],vector=vectors[final[best]].tolist())
        reports[m]={k:dict(zip(FIELDS,mat.mean(0).tolist())) for k,mat in (
            ("reserved",reserve[final[best]]),("old_validation",validation[best]),("pooled",all_rows[best]))}
        reports["common"]={k:dict(zip(FIELDS,mat.mean(0).tolist())) for k,mat in (
            ("reserved",reserve[0]),("old_validation",validation[0]),("pooled",all_rows[0]))}
        np.savez_compressed(OUT/f"selection_{m}.npz",names=names,vectors=vectors,reserve=reserve,
                            finalists=final,validation=validation,winner=best)
    write_json(OUT/"selected.json",dict(labels=meta,settings=weights,metrics=reports,fields=FIELDS,
               common=decode(ZERO).tolist(),protocol=file_sha(OUT/"protocol.json")))
    print({k:(v['name'],reports[k]['pooled']['objective']) for k,v in meta.items()},flush=True)


def verify():
    record=json.loads((OUT/"selected.json").read_text())
    for m in ("hand",*MODES):
        with np.load(OUT/f"selection_{m}.npz") as z:
            finalists=z["finalists"]
            joint=np.concatenate([z["reserve"][finalists],z["validation"]],axis=1)
            j=int(joint[:,:,0].mean(1).argmax());assert j==int(z["winner"])
            np.testing.assert_array_equal(decode(z["vectors"][finalists[j]]),record["settings"][m])
            ids=np.array([5,23,39])
            actual=evaluate(pool(VAL)[ids],radio("hand"),draw=DRAW+5,map_ids=ids,batch=1,motor_policy=load_motor(m))
            np.testing.assert_array_equal([[r[k] for k in FIELDS] for r in actual],z["validation"][j,ids])
            common_rows=evaluate(pool(VAL)[ids],radio("hand"),draw=DRAW,map_ids=ids,batch=2,
                                 motor_policy=team.load_motor())
            np.testing.assert_array_equal([[r[k] for k in FIELDS] for r in common_rows],z["validation"][0,ids])
    print("Geographic role selection and paired reference replays verified.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("operation",choices=("train","verify"))
    p.add_argument("--workers",type=int,choices=range(1,7),default=5)
    args=p.parse_args()
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[name]="1"
    plan()
    if args.operation=="train":
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(train,SEEDS))
            if not (OUT/"selected.json").exists():select(ex)
    verify()


if __name__=="__main__":main()
