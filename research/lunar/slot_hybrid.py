"""Fit a private motor-policy gate under the shared-slot radio protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .decision_experiment import actor, checkpoint, pick, probabilities
from .maps import load_pool
from .slot_learn import sha, write_json
from .slot_mission import Transfer, evaluate


ROOT = Path("results/slot/hybrid")
TRAIN, VAL = Path("data/train64.npz"), Path("data/val64.npz")
SEEDS = (101, 202, 303, 404, 505, 606)
QS = (8, 32, 128, 512, 2048)
GEN, POP, MAPS, ELITE = 7, 16, 20, 4
DRAW = 331711
MEASURES = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois")
FEATURES = ("bias", "elapsed", "direct", "peer", "log_backlog", "own_known", "home_distance",
            "planner_requests_send", "recent_stall", "unexplored_nearby", "last_ticks",
            "slot_soon", "slot_soon_x_planner_send", "direct_x_backlog", "late_x_home_distance")
TRAIN_MODES = ("original", "pure", "constant", "early", "late", "connected", "disconnected",
               "return", "move_only", "proposed_send", "learned")
IDX = {key:i for i,key in enumerate(TRAIN_MODES)}


def spec(q, mode, value=0., weights=None):
    return {"q":int(q), "mode":mode, "value":float(value),
            **({"weights":np.asarray(weights).tolist()} if weights is not None else {})}


def hand_bank():
    # All families have the same two motion proposals and the same radio arbiter.
    policies = [spec(QS[0], "original")]
    for q in QS:
        policies.append(spec(q, "pure"))
        policies.extend(spec(q, "constant", v) for v in (.15,.35,.60,.85))
        for m in ("early","late"):
            policies.extend(spec(q,m,v) for v in (.125,.50,.875))
        policies.extend(spec(q,m) for m in ("connected","disconnected","return","move_only","proposed_send"))
    return policies


def prepare():
    radio = Transfer()
    plan = dict(seeds=SEEDS, q=QS, hand_candidates=hand_bank(), features=FEATURES,
                horizon=512, period=8, training_nav="Matched seed's frozen primitive parent checkpoint",
                radio="Frozen direct translation of the original offline one-bit policy, seed 121",
                radio_sha=sha(radio.path), train=TRAIN.as_posix(), train_sha=sha(TRAIN),
                validation=VAL.as_posix(), validation_sha=sha(VAL), validation_draw=DRAW,
                source_sha={p:sha(p) for p in ("lunar/slot_hybrid.py","native/features.cpp","lunar/slot_env.py",
                                                "native/slot_bridge.cpp")},
                parent_sha={s:sha(checkpoint("primitive",s)) for s in SEEDS},
                train_rng="numpy PCG64 SeedSequence([935831, navigator_seed])",
                learner=dict(generations=GEN, population=POP, maps_per_generation=MAPS, elite=ELITE,
                             procedure="Gaussian and categorical cross-entropy search over local gate coefficients and frontier threshold q. Candidate maps and original action draws paired within generation. Two finalists per generation."),
                objective="Equal weights on final lander target coverage and final lander POI fraction",
                hand_selection="Best pure frontiers and best of entire prespecified fixed bank separately, including original parent. All 48 validation maps. First candidate breaks ties.",
                learned_selection="Highest validation objective among 14 training-advanced finalists. First entry breaks ties.",
                send_proposal="Alternating primitive left/right turns in place by clock parity; actual sends belong solely to the independent radio arbiter.")
    path = ROOT/"protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Frozen motor protocol differs from working source")
    else:
        write_json(path, plan)


@lru_cache(maxsize=8)
def parent(seed):
    return actor("primitive", seed)


class Motor:
    """Per-rover execution from private actor observations, local frontier, and public clock."""
    def __init__(self, seed, choices, repeats=None):
        entries = [choices] if repeats is None else [s for s in choices for _ in range(repeats)]
        qs = {s["q"] for s in entries}
        if len(qs)!=1:
            raise ValueError("A simulator batch must share the frontier reporting threshold")
        self.q = qs.pop()
        self.modes = np.array([IDX[s["mode"]] for s in entries])[:,None]
        self.values = np.array([s["value"] for s in entries])[:,None]
        self.weights = np.array([s.get("weights", np.zeros(len(FEATURES))) for s in entries])[:,None,:]
        self.all_pure = (self.modes==IDX["pure"]).all()
        self.all_original = (self.modes==IDX["original"]).all()
        self.has_learning = (self.modes==IDX["learned"]).any()
        self.parent = None if self.all_pure else parent(seed)

    def motor(self, env, local, mask, u):
        physical = mask.copy()
        physical[...,3] = False
        if self.all_original:
            return self.parent.act(local,physical,uniforms=u)
        suggestion = env.heuristic(self.q)
        phase = local[...,72]
        tick = np.rint(phase*512).astype(np.int32)
        request = suggestion==3
        planner = np.where(request, tick%2, suggestion).astype(np.int32)
        if self.all_pure:
            return planner
        direct, peer = local[...,81], local[...,82]
        if self.has_learning:
            packed = local[...,83]
            backlog = np.log1p(12*packed/np.maximum(1e-5,1-packed))/np.log(128.)
            dist = (abs(local[...,75])+abs(local[...,76]))/2
            soon = (tick%8)>=5
            elements = (np.ones_like(phase),2*phase-1, direct, peer, backlog, local[...,84],dist,
                        request, local[...,95], local[...,:36:4].mean(-1), phase>=.875, soon,
                        soon & request, direct*backlog, phase*dist)
            scores = np.sum(np.stack(elements,axis=-1)*self.weights,axis=-1)
            gate = 1/(1+np.exp(-np.clip(scores,-30.,30.)))
        else:
            gate = np.zeros_like(phase,dtype=np.float64)
        m = self.modes
        # A constant is applied separately so a row of the same object can represent any fixed rule.
        if not self.has_learning or np.any(m!=IDX["learned"]):
            cases = ((m==IDX["original"],0.),(m==IDX["pure"],1.),(m==IDX["constant"], self.values),
                     (m==IDX["early"],phase<self.values),(m==IDX["late"],phase>=self.values),
                     (m==IDX["connected"],direct),(m==IDX["disconnected"],1.-direct),
                     (m==IDX["return"],(direct<.5)&(local[...,83]>.9)),
                     (m==IDX["move_only"],~request),(m==IDX["proposed_send"],request))
            for match,value in cases:
                gate=np.where(match,value,gate)
        prob = (1.-gate[...,None])*probabilities(self.parent,local,physical)[...,:3]
        np.put_along_axis(prob, planner[...,None],
                          np.take_along_axis(prob,planner[...,None],axis=-1)+gate[...,None], axis=-1)
        return pick(prob,u)


def load_motor(seed, method):
    record = json.loads((ROOT/str(seed)/"selected.json").read_text())
    if seed!=record["seed"] or method not in ("hand_nav","fixed_mix","hybrid"):
        raise ValueError("Unrecognized hybrid motor method or seed")
    return Motor(seed,record["policies"][method])


def outcomes(seed, radio, pool, ids, choices, draw):
    data = np.empty((len(choices),len(ids),len(MEASURES)))
    for q in QS:
        matching = [i for i,s in enumerate(choices) if s["q"]==q]
        for start in range(0,len(matching),5):
            group = matching[start:start+5]
            lane_ids = np.tile(ids,len(group))
            policy = Motor(seed,[choices[i] for i in group],repeats=len(ids))
            rows = evaluate(pool[lane_ids],radio,navigator_seed=seed,draw=int(draw),motor_policy=policy,
                            batch=len(lane_ids),map_ids=lane_ids)
            if [r["map"] for r in rows]!=lane_ids.tolist():
                raise ValueError("Mission map ordering changed")
            vals = [[r[k] for k in MEASURES] for r in rows]
            data[group] = np.reshape(vals,(len(group),len(ids),len(MEASURES)))
    return data


def trained_choices(weights, qs):
    return [spec(QS[int(q)],"learned",weights=w) for q,w in zip(qs,weights)]


def fit(seed):
    dest = ROOT/str(seed)
    if (dest/"complete.json").exists():
        verify(seed)
        return
    dest.mkdir(parents=True,exist_ok=True)
    train, val = load_pool(TRAIN), load_pool(VAL)
    val_ids = np.arange(len(val))
    radio = Transfer()
    rng = np.random.default_rng(np.random.SeedSequence([935831,seed]))
    start = time.perf_counter()
    hand = hand_bank()
    fixed = outcomes(seed,radio,val,val_ids,hand,DRAW)
    np.savez_compressed(dest/"hand_validation.npz",outcomes=fixed,ids=val_ids)
    hand_scores = fixed[:,:,0].mean(1)
    fronts = [i for i,s in enumerate(hand) if s["mode"]=="pure"]
    hand_idx, fixed_idx = max(fronts,key=lambda i:hand_scores[i]),int(hand_scores.argmax())
    print(f"{seed} fixed policies screened in {time.perf_counter()-start:.1f}s",flush=True)
    center = rng.normal(0.,.3,len(FEATURES))
    center[0] = -1.
    scale = np.full(len(FEATURES),1.8)
    q_probs = np.full(len(QS),1/len(QS))
    inc_w, inc_q = center.copy(),2
    validation_records = []
    for g in range(GEN):
        eps = rng.normal(size=((POP-2)//2,len(FEATURES)))
        weights = np.vstack((center,inc_w,center+scale*eps,center-scale*eps))
        q = rng.choice(len(QS),POP,p=q_probs)
        q[:2] = [int(q_probs.argmax()),inc_q]
        ids = rng.choice(len(train),MAPS,replace=False)
        draw = int(rng.integers(1,2**31))
        pop = trained_choices(weights,q)
        training = outcomes(seed,radio,train,ids,pop,draw)
        rb = np.argsort(-training[:,:,0].mean(1),kind="stable")
        idx = rb[:ELITE]
        inc_w, inc_q = weights[idx[0]].copy(),int(q[idx[0]])
        center=.35*center+.65*weights[idx].mean(0)
        scale=np.maximum(.35, .35*scale+.65*weights[idx].std(0))
        q_probs=.35*q_probs+.65*(np.bincount(q[idx],minlength=len(QS))+.30)/(ELITE+.30*len(QS))
        finalists=trained_choices(np.stack((inc_w,center)),[inc_q,int(q_probs.argmax())])
        selected=outcomes(seed,radio,val,val_ids,finalists,DRAW)
        validation_records.extend(zip(finalists,selected))
        np.savez_compressed(dest/f"gen_{g:02d}.npz",weights=weights,q_idx=q,ids=ids,draw=draw,
                            outcomes=training,rank=rb,center=center,scale=scale,q_probs=q_probs,
                            final_weights=np.stack((inc_w,center)),final_q_idx=[inc_q,int(q_probs.argmax())],
                            validation=selected)
        print(f"{seed} hybrid generation {g+1}/{GEN} in {time.perf_counter()-start:.1f}s",flush=True)
    selected_w, selected_results = max(validation_records,key=lambda z:z[1][:,0].mean())
    policies = {"hybrid":selected_w,"fixed_mix":hand[fixed_idx],"hand_nav":hand[hand_idx]}
    stats = {"hybrid":selected_results, "fixed_mix":fixed[fixed_idx],"hand_nav":fixed[hand_idx],
             "original":fixed[0]}
    write_json(dest/"selected.json",dict(seed=seed,policies=policies,validation={
        k:dict(zip(MEASURES,r.mean(0).tolist())) for k,r in stats.items()}))
    verify(seed,replay=True)
    archive = sorted(dest.glob("*.npz"))+[dest/"selected.json"]
    write_json(dest/"complete.json",dict(seed=seed,seconds=time.perf_counter()-start,
               train_missions=GEN*POP*MAPS,learned_validation_missions=GEN*2*len(val),
               hand_validation_missions=len(hand)*len(val),verification_missions=3*len(val),
               sha256={f.name:sha(f) for f in archive},protocol_sha256=sha(ROOT/"protocol.json")))


def verify(seed,replay=False):
    dest = ROOT/str(seed)
    selected=json.loads((dest/"selected.json").read_text())
    bank=hand_bank()
    with np.load(dest/"hand_validation.npz") as history:
        fixed=history["outcomes"]
    scores=fixed[:,:,0].mean(1)
    q=[i for i,s in enumerate(bank) if s["mode"]=="pure"]
    choices={"fixed_mix":(bank[int(scores.argmax())],fixed[int(scores.argmax())]),
             "hand_nav":(bank[max(q,key=lambda i:scores[i])],fixed[max(q,key=lambda i:scores[i])])}
    records=[]
    for g in range(GEN):
        with np.load(dest/f"gen_{g:02d}.npz") as group:
            np.testing.assert_array_equal(group["rank"],
                                         np.argsort(-group["outcomes"][:,:,0].mean(1),kind="stable"))
            records.extend(zip(trained_choices(group["final_weights"],group["final_q_idx"]),group["validation"]))
    choices["hybrid"]=max(records,key=lambda pair:pair[1][:,0].mean())
    for method,(chosen,raw) in choices.items():
        assert selected["policies"][method]==chosen
        np.testing.assert_array_equal(raw.mean(0),[selected["validation"][method][k] for k in MEASURES])
        if replay:
            rows=evaluate(load_pool(VAL),Transfer(),navigator_seed=seed,draw=DRAW,batch=16,
                          motor_policy=load_motor(seed,method))
            np.testing.assert_array_equal([[row[k] for k in MEASURES] for row in rows],raw)
    if (dest/"complete.json").exists():
        record=json.loads((dest/"complete.json").read_text())
        assert record["protocol_sha256"]==sha(ROOT/"protocol.json")
        assert all(sha(dest/p)==v for p,v in record["sha256"].items())


def child(seed):
    env=dict(os.environ, MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m","lunar.slot_hybrid","fit","--seed",str(seed)],
                   check=True,env=env,creationflags=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("prepare","train","fit","verify"))
    p.add_argument("--workers",type=int,choices=range(1,5),default=4)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    prepare()
    if args.operation=="fit":
        if args.seed is None:
            p.error("fit requires --seed")
        fit(args.seed)
    elif args.operation=="train":
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(child,SEEDS if args.seed is None else (args.seed,)))
        if all((ROOT/str(s)/"complete.json").exists() for s in SEEDS):
            for s in SEEDS:
                verify(s)
            records=[json.loads((ROOT/str(s)/"selected.json").read_text()) for s in SEEDS]
            means={m:{k:float(np.mean([r["validation"][m][k] for r in records]))
                      for k in MEASURES} for m in records[0]["validation"]}
            write_json(ROOT/"summary.json",dict(seeds=SEEDS,validation_mean=means,
                       source_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/"protocol.json"),
                       selected_sha256={str(s):sha(ROOT/str(s)/"selected.json") for s in SEEDS}))
    elif args.operation=="verify":
        for s in SEEDS if args.seed is None else (args.seed,):
            verify(s,args.replay)
        print("Motor selections, seals and requested replays verified.")


if __name__=="__main__":
    main()
