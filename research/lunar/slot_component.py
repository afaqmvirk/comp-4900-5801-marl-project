"""Supplemental closed-loop ablation of the motor component inside fixed navigator gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .decision_experiment import checkpoint, file_sha as sha, pick, probabilities, table_path
from .evaluate import write_csv
from .maps import digest, load_pool, make_map
from .slot_hand import HandPolicy, load_selected
from .slot_hybrid import SEEDS, load_motor
from .slot_learn import write_json
from .slot_mission import Transfer, evaluate, navigator


ROOT = Path("results/slot/component")
COUNT, SPLIT, DRAWS = 192, 98131, (743291, 743321)
MAP_FILE = ROOT/"maps.npz"
KEYS = ("unique_cells", "unique_pois", "coverage", "poi_coverage", "objective")
ARMS = ("learned_component", "frequency_component", "pure_frontier")
ROSTER = [(m,s,d) for m in ARMS[:2] for s in SEEDS for d in DRAWS] + [(ARMS[2],SEEDS[0],DRAWS[0])]


def sealed(path,record):
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(record)):
            raise ValueError(f"Sealed component evidence differs: {path}")
    else:
        write_json(path,record)


@lru_cache(maxsize=6)
def choices(seed):
    return json.loads((Path("results/slot/hybrid")/str(seed)/"selected.json").read_text())["policies"]


def prepare():
    controls = load_selected()
    if {s["id"] for s in controls.values()}!={"h252"}:
        raise ValueError("Unexpected frozen radio")
    history = sorted(Path("data").rglob("*.npz")) + sorted(Path("results/decision/terrain/maps").glob("*.npz"))
    old_ids = {digest(m) for p in history for m in load_pool(p)}
    manifest = ROOT/"terrain.json"
    if MAP_FILE.exists():
        grids = load_pool(MAP_FILE)
    else:
        ROOT.mkdir(parents=True,exist_ok=True)
        rng = np.random.default_rng(np.random.SeedSequence([58014900,SPLIT]))
        grids = []
        while len(grids)<COUNT:
            m,_ = make_map(rng,64,.15)
            if m is not None:
                grids.append(m)
        grids=np.stack(grids)
        np.savez_compressed(MAP_FILE,maps=grids)
    ids = [digest(m) for m in grids]
    if len(set(ids))!=COUNT or not old_ids.isdisjoint(ids):
        raise ValueError("Component terrain overlap detected")
    sealed(manifest,dict(split=SPLIT,count=COUNT,raw_sha256=digest(grids),ids=ids,
                         previous_pools={p.as_posix():sha(p) for p in history}))
    paths=[Path("lunar")/p for p in ("slot_component.py","maps.py","slot_env.py","slot_hand.py",
                                     "slot_hybrid.py","slot_mission.py","decision_experiment.py")]
    paths += [Path("native")/p for p in ("slot_bridge.cpp","sim.cpp","features.cpp")]
    paths += [Path("results/slot/hand/selected.json"),Path("results/slot/hybrid/summary.json"),manifest,MAP_FILE]
    for s in SEEDS:
        table=table_path("primitive",s)
        fit=json.loads(table.with_suffix(".json").read_text())
        if fit["policy"]!=sha(checkpoint("primitive",s)) or fit["table_sha"]!=sha(table):
            raise ValueError(f"Historical frequency control does not match parent {s}")
        paths.extend([table,table.with_suffix(".json"),checkpoint("primitive",s),
                      Path("results/slot/hybrid")/str(s)/"selected.json"])
    if any(choices(s)["fixed_mix"]["mode"] not in ("constant","late") for s in SEEDS):
        raise ValueError("Unexpected selected gate")
    if len({json.dumps(choices(s)["hand_nav"],sort_keys=True) for s in SEEDS})!=1:
        raise ValueError("Pure frontier cannot be run once across all parents")
    sealed(ROOT/"protocol.json",dict(timing="Supplemental study registered before its author examined previous or current confirmation outcomes.",
           terrain_split=SPLIT, terrain_count=COUNT, requested_hazards=.15, side=64, radio="h252",
           seeds=SEEDS, draws=DRAWS, horizon=512, period=8, roster=ROSTER,
           question="How much do fine-grained learned motor choices contribute within the already selected fixed navigator gate?",
           primary="Learned motor component minus its historical matched-frequency motor component; all other policy components and paired randomness fixed.",
           support="Frequency table keyed by historical parent, current direct link, physical SEND eligibility, last forward failure and clock eighth. Condition its row on the three motor commands before mixing with the identical frontier proposal.",
           selection="All slot policies and hand gate choices frozen on preceding original validation. No tuning or selection on this terrain.",
           gates={str(s):choices(s)["fixed_mix"] for s in SEEDS}, fixed_frontier=choices(SEEDS[0])["hand_nav"],
           primary_endpoints=["coverage","poi_coverage"], publish=KEYS,
           uncertainty="Pair and average the two action streams within (parent,terrain), then resample both axes independently, shared across arms. 20,000 draws, percentile 97.5% two-sided intervals for two primary fractions, 95% descriptive intervals also shown.",
           bootstrap_seed=41098131,sha256={p.as_posix():sha(p) for p in paths}))


class SubstitutedMotor:
    """The frozen fixed gate with either parent distribution as its input."""
    def __init__(self, seed, source):
        self.gate=choices(seed)["fixed_mix"]
        self.source=source
        self.parent=navigator(seed,"compressed" if source=="frequency" else "trained")

    def motor(self,env,local,mask,u):
        suggestion=env.heuristic(self.gate["q"])
        phase=local[...,72]
        action=np.where(suggestion==3,np.rint(phase*512).astype(int)%2,suggestion)
        if self.gate["mode"]=="late":
            g=phase>=self.gate["value"]
        elif self.gate["mode"]=="constant":
            g=np.full(phase.shape,self.gate["value"],dtype=np.float64)
        else:
            raise ValueError("Unsupported locked gate")
        if self.source=="frequency":
            # The legacy table needs the *physical* SEND eligibility as its stratum.
            p=self.parent.probabilities(local,mask)[...,:3]
            p=p/p.sum(-1,keepdims=True)
        else:
            allowed=mask.copy()
            allowed[...,3]=False
            p=probabilities(self.parent,local,allowed)[...,:3]
        return pick((1.-g[...,None])*p + g[...,None]*np.eye(3)[action],u)


def controller(name,seed):
    if name=="learned_component":
        return load_motor(seed,"fixed_mix")
    if name=="frequency_component":
        return SubstitutedMotor(seed,"frequency")
    if name=="pure_frontier":
        return load_motor(seed,"hand_nav")
    raise ValueError(name)


def run_one(group):
    name,seed,draw=group
    path=ROOT/"raw"/name/str(seed)/f"{draw}.csv"
    if path.exists():
        return
    rows=evaluate(load_pool(MAP_FILE),HandPolicy(load_selected()["joint"]),navigator_seed=seed,draw=draw,
                  motor_policy=controller(name,seed),batch=64)
    write_csv(path,rows)


def check_original():
    # The counterfactual code reimplements only the two frozen gate equations.
    # Validate both against archived actual locomotion on old maps before deployment.
    val=load_pool("data/val64.npz")[:12]
    from .slot_hybrid import hand_bank
    for s in SEEDS:
        gate=choices(s)["fixed_mix"]
        i=hand_bank().index(gate)
        with np.load(Path("results/slot/hybrid")/str(s)/"hand_validation.npz") as z:
            actual=z["outcomes"][i,:len(val)]
        replay=evaluate(val,Transfer(),navigator_seed=s,draw=331711,batch=4,
                        motor_policy=SubstitutedMotor(s,"learned"))
        np.testing.assert_array_equal([[r[k] for k in ("objective","coverage","poi_coverage","unique_cells","unique_pois")]
                                      for r in replay],actual)


def raw(group,ids):
    name,s,d=group
    path=ROOT/"raw"/name/str(s)/f"{d}.csv"
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    expected=list(zip(range(COUNT),ids,[d]*COUNT))
    if [(int(r["map"]),r["map_hash"],int(r["draw"])) for r in rows]!=expected:
        raise ValueError("Incorrect component trajectory IDs")
    data=np.array([[float(r[k]) for k in KEYS] for r in rows])
    denom=np.array([[int(r["target"]),int(r["total_pois"])] for r in rows])
    np.testing.assert_allclose(data[:,:2]/denom,data[:,2:4],rtol=0,atol=1e-12)
    np.testing.assert_allclose(data[:,2:4].mean(1),data[:,4],rtol=0,atol=1e-12)
    return data,sha(path)


def summarize():
    ids=json.loads((ROOT/"terrain.json").read_text())["ids"]
    index,results={},{}
    for group in ROSTER:
        data,file=raw(group,ids)
        results[group]=data
        index["/".join(map(str,group))]=file
    base=results[ARMS[2],SEEDS[0],DRAWS[0]]
    panel={a:np.stack([np.mean([results[a,s,d] for d in DRAWS],axis=0) for s in SEEDS]) for a in ARMS[:2]}
    panel[ARMS[2]]=np.broadcast_to(base,(len(SEEDS),*base.shape))
    rng=np.random.default_rng(41098131)
    sw=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=20000)/len(SEEDS)
    mw=rng.multinomial(COUNT,np.full(COUNT,1/COUNT),size=20000)/COUNT
    stats,per_seed=[],[]
    for a,b in ((ARMS[0],ARMS[1]),(ARMS[0],ARMS[2]),(ARMS[1],ARMS[2])):
        diff=panel[a]-panel[b]
        for i,k in enumerate(KEYS):
            x=diff[:,:,i]
            res=np.sum((mw @ x.T)*sw,axis=1)
            lower975,lower95,upper95,upper975=np.percentile(res,[1.25,2.5,97.5,98.75])
            stats.append(dict(left=a,right=b,metric=k,mean=float(x.mean()),lower95=float(lower95),
                              upper95=float(upper95),lower975=float(lower975),upper975=float(upper975),
                              positive_parent_means=int((x.mean(1)>0).sum()),parents=len(SEEDS),maps=COUNT))
            per_seed.extend(dict(left=a,right=b,metric=k,seed=s,mean=float(val)) for s,val in zip(SEEDS,x.mean(1)))
    means=[dict(arm=a,metric=k,mean=float(v[...,i].mean())) for a,v in panel.items() for i,k in enumerate(KEYS)]
    write_csv(ROOT/"means.csv",means)
    write_csv(ROOT/"contrasts.csv",stats)
    write_csv(ROOT/"parents.csv",per_seed)
    sealed(ROOT/"verified.json",dict(protocol_sha256=sha(ROOT/"protocol.json"),maps=COUNT,
           distinct_missions=COUNT*len(ROSTER),raw_sha256=index,
           derived_sha256={p:sha(ROOT/p) for p in ("means.csv","contrasts.csv","parents.csv")}))


def replay():
    ids=np.array([17,95])
    maps=load_pool(MAP_FILE)[ids]
    for group in ROSTER:
        method,seed,draw=group
        rows=evaluate(maps,HandPolicy(load_selected()["joint"]),navigator_seed=seed,draw=draw,
                      map_ids=ids,batch=1,motor_policy=controller(method,seed))
        path=ROOT/"raw"/method/str(seed)/f"{draw}.csv"
        with path.open(newline="") as file:
            archived=list(csv.DictReader(file))
        for i,row in zip(ids,rows):
            for k,v in row.items():
                recorded=archived[i][k]
                if not (recorded==v if isinstance(v,str) else float(recorded)==v):
                    raise ValueError(f"Replay differs at {group}, map {i}, field {k}")


def child(group):
    args=[sys.executable,"-m","lunar.slot_component","one","--arm",group[0],"--seed",str(group[1]),"--draw",str(group[2])]
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run(args,env=env,check=True,creationflags=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("prepare","run","one","verify"))
    p.add_argument("--workers",type=int,default=3,choices=range(1,5))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--draw",type=int,choices=DRAWS)
    args=p.parse_args()
    if args.operation=="one":
        group=(args.arm,args.seed,args.draw)
        if group not in ROSTER or not (ROOT/"protocol.json").exists():
            raise ValueError("Unregistered component group or missing protocol")
        run_one(group)
        return
    prepare()
    if args.operation=="run":
        check_original()
        with ThreadPoolExecutor(args.workers) as workers:
            list(workers.map(child,ROSTER))
        summarize()
        replay()
    elif args.operation=="verify":
        check_original()
        summarize()
        replay()
    print(args.operation,"complete",flush=True)


if __name__=="__main__":
    main()
