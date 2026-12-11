"""Freeze, run and replay the integrated radio and navigation confirmation matrix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np

from .decision_experiment import PRIMITIVE, checkpoint, file_sha
from .evaluate import write_csv
from .maps import digest, load_pool
from .slot_maps import ROOT as DATA, DRAWS
from .slot_mission import ROOT, AlwaysHolder, Transfer, evaluate

FAMILIES = ("transfer", "cem", "fork", "residual")
MOTIONS = ("trained", "compressed", "retuned", "hybrid", "hand_nav", "fixed_mix")
TRAIN_SEEDS = (173,269,397,557,677,809,947,1103)


class FollowBit(AlwaysHolder):
    def grant(self, context, private, bit):
        return bit.astype(bool)


@lru_cache(maxsize=32)
def radio(name, fit=0):
    if name=="transfer":
        return Transfer()
    if name=="hand":
        from .slot_hand import HandPolicy, load_selected
        return HandPolicy(load_selected()["joint"])
    if name=="cem":
        from .slot_learn import load_policy
        return load_policy(fit)
    if name=="fork":
        from .slot_forkfit import load_policy
        return load_policy()
    if name=="residual":
        from .slot_residual import load_policy
        return load_policy()
    if name=="coin":
        return FollowBit()
    if name=="tdma":
        return AlwaysHolder()
    raise ValueError(f"Unknown radio {name}")


@dataclass(frozen=True)
class Arm:
    cohort: str
    movement: str
    radio: str
    fit: int
    nav: int
    period: int
    draw: int
    bit: str = "true"

    @property
    def relative(self):
        return Path(self.cohort)/f"p{self.period}"/self.movement/self.radio/self.bit/str(self.fit)/str(self.nav)/f"{self.draw}.csv"


def matrix(cohort):
    rows=[]
    if cohort=="motion":
        return [Arm(cohort,m,r,0,n,8,d) for m in MOTIONS for r in ("hand","transfer")
                for n in PRIMITIVE[:6] for d in DRAWS[cohort]]
    for r in ("hand","tdma","coin",*FAMILIES):
        fits = TRAIN_SEEDS if cohort=="radio" and r=="cem" else (TRAIN_SEEDS[0] if r=="cem" else 0,)
        for f in fits:
            modes = ["coin"] if r=="coin" else ["true"]
            if cohort=="radio" and r in FAMILIES and (r!="cem" or f==TRAIN_SEEDS[0]):
                modes += ["silence","resampled"]
            for mode in modes:
                rows.extend(Arm(cohort,"trained",r,f,n,p,d,mode)
                            for n in (PRIMITIVE if cohort=="radio" else PRIMITIVE[:3])
                            for p in ((8,) if cohort=="radio" else (4,16)) for d in DRAWS[cohort])
    return rows


def immutable(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=record:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


def rates(rule, fit):
    path = ROOT/"bit_rates"/f"{rule}_{fit}.json"
    if not path.exists():
        counts = np.zeros(64,int)
        ones = np.zeros(64,int)
        def observe(slot,contest,bits):
            counts[slot] += int(contest.sum())
            ones[slot] += int(bits[contest].sum())
        evaluate(load_pool("data/train64.npz")[:128],radio(rule,fit),draw=833027,probe=observe)
        immutable(path, dict(counts=counts.tolist(),ones=ones.tolist(),
                             probabilities=((ones+.5)/(counts+1)).tolist()))
    return json.loads(path.read_text())["probabilities"]


def files_for(cohort):
    dirs = ("hand","navigation","hybrid") if cohort=="motion" else ("hand","training","forkfit","residual")
    names = ["slot_mission","slot_env","slot_study","slot_maps","slot_hand"]
    names += ["slot_nav","slot_hybrid"] if cohort=="motion" else ["slot_learn","slot_forkfit","slot_residual"]
    paths=[Path("lunar")/f"{name}.py" for name in names]
    paths += [Path("SLOT_PROTOCOL.md"), DATA/"manifest.json", DATA/f"{cohort}.npz", Transfer().path]
    paths += [Path("native")/f for f in ("slot_bridge.cpp","bridge.cpp","sim.cpp","sim.hpp","features.cpp","features.hpp")]
    paths += [Path("lunar")/f for f in ("decision_experiment.py","env.py","evaluate.py","maps.py","learn.py")]
    if cohort=="motion":
        from .decision_experiment import table_path
        paths += [table_path("primitive",n) for n in PRIMITIVE[:6]]
    paths += [checkpoint("primitive",n) for n in PRIMITIVE]
    for sub in dirs:
        directory=ROOT/sub
        if not directory.exists():
            raise ValueError(f"Missing {directory}")
        paths.extend(p for p in directory.rglob("*") if p.is_file() and p.suffix in (".npz",".pt",".json",".sha256") and p.name!="audit.json")
    return sorted(set(paths))


def seal(cohort):
    from .slot_hand import load_selected
    if len({spec["id"] for spec in load_selected().values()})!=1:
        raise ValueError("Endpoint-specific hand winners differ: expand the deployment matrix")
    if cohort=="motion":
        from .slot_mission import navigator
        for m in MOTIONS:
            for s in PRIMITIVE[:6]:
                navigator(s,m)
    else:
        for rule in FAMILIES:
            for f in (TRAIN_SEEDS if rule=="cem" else (0,)):
                radio(rule,f)
            if cohort=="radio":
                rates(rule,TRAIN_SEEDS[0] if rule=="cem" else 0)
    paths=files_for(cohort)
    if cohort=="radio":
        paths.extend((ROOT/"bit_rates").glob("*.json"))
    record={"cohort":cohort, "endpoint":"final unique targets and final unique POIs",
            "inputs":{p.as_posix():file_sha(p) for p in paths},
            "arms":[a.relative.as_posix() for a in matrix(cohort)]}
    immutable(ROOT/"seals"/f"{cohort}.json",record)
    print("Sealed",cohort,len(record["arms"]),"policy/draw groups",flush=True)


@lru_cache(maxsize=3)
def pool(cohort):
    maps=load_pool(DATA/f"{cohort}.npz")
    manifest=json.loads((DATA/"manifest.json").read_text())
    if digest(maps)!=manifest[cohort]["sha256"]:
        raise ValueError("Terrain differs from sealed metadata")
    return maps


def run(arg):
    path=ROOT/"episodes"/arg.relative
    if path.is_file():
        return
    bit_rates = rates(arg.radio,arg.fit) if arg.bit=="resampled" else None
    rows=evaluate(pool(arg.cohort),radio(arg.radio,arg.fit),navigator_seed=arg.nav,
                  draw=arg.draw,period=arg.period,movement=arg.movement,
                  bit_mode=arg.bit,bit_rates=bit_rates)
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    write_csv(temp,rows)
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("seal","run"))
    parser.add_argument("cohort",choices=("radio","motion","bandwidth"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    seal(args.cohort)
    if args.action=="run":
        jobs=[a for a in matrix(args.cohort) if not (ROOT/"episodes"/a.relative).exists()]
        with ProcessPoolExecutor(args.workers) as ex:
            for j,_ in enumerate(ex.map(run,jobs),1):
                if j%40==0 or j==len(jobs):
                    print(args.cohort,j,"/",len(jobs),flush=True)


if __name__=="__main__":
    main()
