"""Optimize private deadline-bank decisions on physical lander receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from .decision_experiment import file_sha
from .maps import load_pool
from .slot_banking_study import SEEDS, OUT, METRICS, freeze
from .slot_mission import evaluate
from .slot_study import radio


FIT = OUT/"learn"
TRAIN, VAL = Path("data/train64.npz"),Path("data/val64.npz")
GEN, POP, NMAP, ELITES = 7, 18, 24, 5
RESERVE = 96
DRAW = 833319
TERMS = ("reserve","route_ticks","route_turns","pending_cells","pending_pois","direct",
         "recent_direct","away","ack_age","invite","known","late_cargo",
         "minimum_cargo","minimum_direct","minimum_poi","minimum_route")
DIM = len(TERMS)
METHODS = ("learned","sham")


def plan():
    reserve=np.sort(np.random.default_rng(974831).choice(1024,RESERVE,replace=False))
    freeze(FIT/"protocol.json",dict(train=TRAIN.as_posix(),validation=VAL.as_posix(),train_sha=file_sha(TRAIN),
           validation_sha=file_sha(VAL),reserve_training_map_ids=reserve.tolist(),seeds=SEEDS,private_terms=TERMS,
           generations=GEN,population=POP,training_maps=NMAP,elite_count=ELITES,radio="hand h252",
           init="Shared strongest old-validation hand trigger; all-zero residual reproduces it. CEM center receives an independent per-fit small perturbation for both matched optimizers.",
           model="Learn additive corrections to the hand rule's time-to-return margin and minimum-cargo margin from each rover's own inputs. Commit only when both corrected margins reach zero. No privileged episode state used for decisions.",
           optimizer="Mirrored Gaussian cross-entropy search with 65% elite mean/spread updates and a 25% spread floor. Identical initial weights, perturbations and map IDs for learned and sham. Only learned ranks use episode reward; sham ranks come from an independent random permutation. Both archives include physical training outcomes.",
           reward="0.5*(end-of-mission lander target coverage + lander POI coverage)",
           advance="Each generation advances its ranked winner and updated center. On 96 permanently reserved original training-pool maps, retain the top three distinct parameter vectors among the 14 finalists by joint mean; break ties by order. Never use these 96 maps for CEM updates.",
           selection="A finalist must match or improve both endpoints versus the exact hand anchor on the reserved maps AND separately on the original 48 validation maps. Among qualifying finalists and the anchor choose highest joint validation objective. Exact ties retain anchor then earliest finalist.",
           selected_endpoints=METRICS,draw=DRAW, training_rng="[569113,fit seed]",sham_rng="[830593,fit seed]"))
    return reserve


class BankingSelector:
    def __init__(self, hand_spec, weights):
        from .slot_banking import HandRule
        self.base=HandRule(hand_spec)
        self.never=hand_spec["kind"]=="never"
        self.w=np.atleast_2d(np.asarray(weights,dtype=np.float64))[:,None,:]
        if self.w.shape[2]!=DIM or not np.isfinite(self.w).all():
            raise ValueError("Invalid private banking parameters")

    def __call__(self, x, u):
        w=self.w
        deadline,cargo=self.base.margins(x)
        left,steps,ticks,pending,points,direct,peer,away,ack,recent,known,invite,committed=x.transpose(2,0,1)
        if self.never:
            deadline=ticks+invite+8-left
            cargo=pending-1
        cargo_share=np.minimum(pending/512.,3.)
        science=np.minimum(points/24.,3.)
        time_adjust=(16*w[...,0]+w[...,1]*np.minimum(ticks,100.)*.7+
                     w[...,2]*np.clip(ticks-steps,0.,24.)+w[...,3]*cargo_share*30+
                     w[...,4]*science*30+w[...,5]*direct*24+w[...,6]*(recent-.5)*32+
                     w[...,7]*np.minimum(away,100.)*.35+w[...,8]*np.minimum(ack,128.)*.25+
                     w[...,9]*invite+w[...,10]*(known-.35)*40+
                     w[...,11]*cargo_share*np.clip((128.-left)/128.,0.,1.)*42)
        cargo_adjust=(w[...,12]*38+w[...,13]*direct*35+w[...,14]*science*30+
                      w[...,15]*np.minimum(ticks,80.)*.65)
        gate=(deadline+time_adjust>=0)&(cargo+cargo_adjust>=0)
        if self.never:
            gate &= np.any(w!=0,axis=-1)
        return gate


def load_selector(seed,kind):
    record=json.loads((FIT/str(seed)/"selected.json").read_text())
    if kind not in METHODS or record["seed"]!=seed:
        raise ValueError("Unknown learned-banking deployment")
    return BankingSelector(record["hand"], record[kind]["weights"])


def evaluate_vectors(pool,ids,vectors,anchor):
    from .slot_banking import BankMotor
    data=[]
    for start in range(0,len(vectors),4):
        block=vectors[start:start+4]
        lanes=np.tile(ids,len(block))
        selector=BankingSelector(anchor,np.repeat(block,len(ids),axis=0))
        results=evaluate(pool[lanes],radio("hand"),draw=DRAW,map_ids=lanes,batch=len(lanes),
                         motor_policy=BankMotor(selector))
        if [r["map"] for r in results]!=lanes.tolist():
            raise ValueError("Candidate lane order changed")
        values=np.array([[r[k] for k in METRICS] for r in results])
        data.extend(values.reshape(len(block),len(ids),len(METRICS)))
    return np.array(data)


def shortlist(vectors,evidence):
    rank=np.argsort(-evidence[:,:,-1].mean(1),kind="stable")
    selected=[]
    for i in rank:
        if all(not np.array_equal(vectors[i],vectors[j]) for j in selected):
            selected.append(int(i))
        if len(selected)==3:
            break
    return selected


def choose(candidates,reserve,val):
    baseline_res=reserve[0,:,2:4].mean(0)
    baseline_val=val[0,:,2:4].mean(0)
    winner=0
    for i in range(1,len(candidates)):
        if min(reserve[i,:,2:4].mean(0)-baseline_res)>=0 and min(val[i,:,2:4].mean(0)-baseline_val)>=0:
            if val[i,:,-1].mean()>val[winner,:,-1].mean():
                winner=i
    return winner


def fit(seed):
    from .slot_banking import load_hand
    dest=FIT/str(seed)
    if (dest/"complete.json").exists():
        verify(seed)
        return
    dest.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    hand=load_hand()
    train,val=load_pool(TRAIN),load_pool(VAL)
    reserve=np.array(json.loads((FIT/"protocol.json").read_text())["reserve_training_map_ids"])
    available=np.setdiff1d(np.arange(len(train)),reserve)
    rng=np.random.default_rng(np.random.SeedSequence([569113,seed]))
    noise=np.random.default_rng(np.random.SeedSequence([830593,seed]))
    initial=.20*rng.standard_normal(DIM)
    center={k:initial.copy() for k in METHODS}
    scale={k:np.full(DIM,.85) for k in METHODS}
    incumbent={k:np.zeros(DIM) for k in METHODS}
    advanced={k:[] for k in METHODS}
    for g in range(GEN):
        ids=rng.choice(available,NMAP,replace=False)
        eps=rng.standard_normal(((POP-2)//2,DIM))
        for kind in METHODS:
            pop=np.clip(np.vstack((center[kind],incumbent[kind],center[kind]+eps*scale[kind],
                                   center[kind]-eps*scale[kind])),-4.,4.)
            outcomes=evaluate_vectors(train,ids,pop,hand)
            rank=(np.argsort(-outcomes[:,:,-1].mean(1),kind="stable") if kind=="learned"
                  else noise.permutation(POP))
            elite=pop[rank[:ELITES]]
            incumbent[kind]=elite[0].copy()
            center[kind]=.35*center[kind]+.65*elite.mean(0)
            scale[kind]=np.maximum(.85*.25,.35*scale[kind]+.65*elite.std(0))
            finalists=np.stack((incumbent[kind],center[kind]))
            advanced[kind].extend(finalists)
            np.savez_compressed(dest/f"{kind}_{g}.npz",ids=ids,pop=pop,outcomes=outcomes,rank=rank,
                                finalists=finalists,center=center[kind],scale=scale[kind])
        print(f"Banking fit {seed} generation {g+1}/{GEN} ({time.perf_counter()-start:.0f}s)",flush=True)
    saved={"seed":seed,"hand":hand}
    anchor_res=evaluate_vectors(train,reserve,np.zeros((1,DIM)),hand)[0]
    anchor_val=evaluate_vectors(val,np.arange(len(val)),np.zeros((1,DIM)),hand)[0]
    for kind in METHODS:
        finalists=np.stack(advanced[kind])
        screening=evaluate_vectors(train,reserve,finalists,hand)
        ids=shortlist(finalists,screening)
        candidates=np.vstack((np.zeros(DIM),finalists[ids]))
        res=np.concatenate((anchor_res[None,:],screening[ids]),axis=0)
        validation=np.concatenate((anchor_val[None,:],evaluate_vectors(val,np.arange(len(val)),finalists[ids],hand)),axis=0)
        win=choose(candidates,res,validation)
        saved[kind]=dict(weights=candidates[win].tolist(),winner=win,hand_fallback=(win==0),
                         validation=dict(zip(METRICS,validation[win].mean(0).tolist())),
                         reserve=dict(zip(METRICS,res[win].mean(0).tolist())))
        np.savez_compressed(dest/f"{kind}_check.npz",finalists=finalists,reserve_ids=reserve,reserve_all=screening,
                            advanced_indices=ids,candidates=candidates,eligible_reserve=res,validation=validation)
    freeze(dest/"selected.json",saved)
    verify(seed,replay=True)
    freeze(dest/"complete.json",dict(seed=seed,seconds=time.perf_counter()-start,
           training_missions=2*GEN*POP*NMAP,files={p.name:file_sha(p) for p in dest.iterdir() if p.suffix in (".npz",".json")},
           trainer_sha=file_sha(Path(__file__)),protocol=file_sha(FIT/"protocol.json")))


def verify(seed,replay=False):
    from .slot_banking import BankMotor,HandRule
    dest=FIT/str(seed)
    record=json.loads((dest/"selected.json").read_text())
    for kind in METHODS:
        with np.load(dest/f"{kind}_check.npz") as a:
            ids=shortlist(a["finalists"],a["reserve_all"])
            np.testing.assert_array_equal(ids,a["advanced_indices"])
            win=choose(a["candidates"],a["eligible_reserve"],a["validation"])
            assert win==record[kind]["winner"]
            np.testing.assert_array_equal(a["candidates"][win],record[kind]["weights"])
            if replay:
                pool=load_pool(VAL)
                rows=evaluate(pool,radio("hand"),draw=DRAW,batch=16,motor_policy=BankMotor(load_selector(seed,kind)))
                np.testing.assert_array_equal([[r[k] for k in METRICS] for r in rows],a["validation"][win])
                rows=evaluate(pool[:12],radio("hand"),draw=DRAW,batch=3,
                              motor_policy=BankMotor(HandRule(record["hand"])))
                np.testing.assert_array_equal([[r[k] for k in METRICS] for r in rows],a["validation"][0,:12])
    if (dest/"complete.json").exists():
        r=json.loads((dest/"complete.json").read_text())
        if r["trainer_sha"]!=file_sha(Path(__file__)) or r["protocol"]!=file_sha(FIT/"protocol.json"):
            raise ValueError("Banking trainer changed")
        for p,v in r["files"].items():
            if file_sha(dest/p)!=v:
                raise ValueError(f"Changed banking fit evidence {p}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("plan","train","verify"))
    p.add_argument("--workers",choices=range(1,7),default=5,type=int)
    p.add_argument("--seed",choices=SEEDS,type=int)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    plan()
    seeds=SEEDS if args.seed is None else (args.seed,)
    if args.operation=="train":
        with ProcessPoolExecutor(args.workers) as workers:
            list(workers.map(fit,seeds))
        for seed in seeds:
            verify(seed)
    if args.operation=="verify":
        for seed in seeds:
            verify(seed,args.replay)
    print(args.operation,"complete",flush=True)


if __name__=="__main__":
    main()
