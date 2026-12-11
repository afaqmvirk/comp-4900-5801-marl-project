"""Matched frontier parameter search with training fitness ranks randomized."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np

from .decision_experiment import file_sha, json_write
from .evaluate import write_csv
from . import team_planner as planner


OUT=Path("results/ship/sham")
RANK_ENTROPY=467791


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_motor(seed=None):
    record=json.loads((OUT/"selection.json").read_text())
    name=record["winner"] if seed is None else str(int(seed))
    return planner.Motor(record["settings"][name])


def fit(args):
    seed,base,reserved=args
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    if (root/"fit.json").exists():
        return
    prior=json.loads((planner.ROOT/"cem"/str(seed)/"fit.json").read_text())
    search=np.random.default_rng(np.random.SeedSequence([531183,seed]))
    ranks=np.random.default_rng(np.random.SeedSequence([RANK_ENTROPY,seed]))
    available=np.setdiff1d(np.arange(1024),np.r_[reserved,planner.train_ids()])
    center=np.array([base[k] for k in planner.CEM_KEYS])
    scale=planner.INITIAL_SCALE.copy()
    generations=[]
    finalists={}
    for g in range(5):
        eps=search.normal(size=(6,len(planner.CEM_KEYS)))
        pop=np.clip(np.vstack([center,center+eps*scale,center-eps*scale]),planner.LOWER,planner.UPPER)
        options={f"g{g}p{i:02d}":planner._decode(p,base) for i,p in enumerate(pop)}
        ids=search.choice(available,16,replace=False)
        if ids.tolist()!=prior["generations"][g]["ids"]:
            raise ValueError("Training map schedule differs from true-feedback sibling")
        if g==0 and options!=prior["generations"][0]["settings"]:
            raise ValueError("Initial population differs from sibling")
        # Draw without looking at episode outcomes, including held-back training finalists.
        perm=ranks.permutation(len(pop))
        episodes=planner.panel("train",ids,options,1)
        scores=planner.summarize(options,episodes)
        if g==0:
            if [r["candidate"] for r in scores]!=[r["candidate"] for r in prior["generations"][g]["scores"]]:
                raise ValueError("Initial population produced different true outcomes")
            for a,b in zip(scores,prior["generations"][g]["scores"]):
                if any(not np.isclose(a[k],b[k],atol=1e-9,rtol=0) for k in planner.MEASURES):
                    raise ValueError("Initial population endpoints changed")
        write_csv(root/f"generation{g}.csv",episodes)
        elites=pop[perm[:4]]
        center=.35*center+.65*elites.mean(axis=0)
        scale=np.maximum(.2*planner.INITIAL_SCALE,.35*scale+.65*elites.std(axis=0))
        finalists[f"sh{seed}g{g}best"]=options[list(options)[perm[0]]]
        finalists[f"sh{seed}g{g}center"]=planner._decode(center,base)
        generations.append(dict(generation=g,train_ids=ids.tolist(),settings=options,
                                logged_true_scores=scores,applied_random_rank=perm.tolist(),
                                next_center=center.tolist(),next_scale=scale.tolist()))
    reserved_rank=ranks.permutation(len(finalists))
    winner=list(finalists)[reserved_rank[0]]
    episodes=planner.panel("train",reserved,finalists,1)
    write_csv(root/"reserved_train.csv",episodes)
    json_write(root/"fit.json",dict(seed=seed,generations=generations,reserved_ids=reserved.tolist(),
               finalists=finalists,logged_reserved_scores=planner.summarize(finalists,episodes),
               reserved_random_rank=reserved_rank.tolist(),winner=winner,settings=finalists[winner]))


def run(workers):
    OUT.mkdir(exist_ok=True,parents=True)
    source=planner.ROOT/"selected.json"
    if file_sha(source)!=(planner.ROOT/"selected.sha256").read_text().strip():
        raise ValueError("Reference planner has not been sealed")
    reference=json.loads(source.read_text())
    pointer=read(planner.ROOT/"train_scores.csv")[0]["candidate"]
    base=json.loads((planner.ROOT/"train_settings.json").read_text())[pointer]
    reserved=np.random.default_rng(532101).choice(np.setdiff1d(np.arange(1024),planner.train_ids()),48,replace=False)
    plan=dict(anchored_initial=pointer,base=base,reference=file_sha(source),seeds=planner.CEM_SEEDS,
              rank_stream=RANK_ENTROPY,train_pool=file_sha("data/train64.npz"),val_pool=file_sha("data/val64.npz"),
              training="Same 5 generations, 13 initial/antithetic proposals, generation terrain IDs, four elites, update formula, and selection budget. Scores are computed and recorded, with independent PCG64 permutations applied to generation and reserve rankings.",
              selection="One randomly ranked reserve finalist per seed, then the best of three on 48 original validation maps by true joint endpoint. Keep all three finalists. Identical initial hand-grid screening and true final validation shared with reference.",
              radio=reference["radio"])
    path=OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(plan)):
        raise ValueError("Control protocol changed")
    json_write(path,plan)
    with ProcessPoolExecutor(min(workers,3)) as ex:
        list(ex.map(fit,[(seed,base,reserved) for seed in planner.CEM_SEEDS]))
    records=[json.loads((OUT/str(seed)/"fit.json").read_text()) for seed in planner.CEM_SEEDS]
    options={r["winner"]:r["settings"] for r in records}
    labels={r["winner"]:str(r["seed"]) for r in records}
    rows=planner.panel("val",np.arange(48),options,workers)
    scores=planner.summarize(options,rows)
    write_csv(OUT/"validation_episodes.csv",rows)
    write_csv(OUT/"validation_scores.csv",scores)
    val=read(planner.ROOT/"validation_scores.csv")
    compar=[]
    for r in records:
        parent=json.loads((planner.ROOT/"cem"/str(r["seed"])/"fit.json").read_text())["winner"]
        real,=[row for row in val if row["candidate"]==parent]
        fake,=[row for row in scores if row["candidate"]==r["winner"]]
        compar.append(dict(seed=r["seed"],true_candidate=parent,sham_candidate=r["winner"],
              **{f"true_{k}":real[k] for k in planner.MEASURES},
              **{f"sham_{k}":fake[k] for k in planner.MEASURES},
              **{f"true_minus_sham_{k}":float(real[k])-fake[k] for k in planner.MEASURES}))
    write_csv(OUT/"validation_matched.csv",compar)
    record=dict(winner=labels[scores[0]["candidate"]],label=scores[0]["candidate"],
                settings={str(r["seed"]):r["settings"] for r in records},sibling=file_sha(source),
                validations=file_sha(OUT/"validation_episodes.csv"),source=file_sha(__file__),
                all_seed_evidence={str(r["seed"]):file_sha(OUT/str(r["seed"])/"fit.json") for r in records})
    seal=OUT/"selection.json"
    if seal.exists() and json.loads(seal.read_text())!=record:
        raise ValueError("Randomized control selection changed")
    json_write(seal,record)
    print("Random-rank selected",record["label"],scores[0]["objective"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if not 1<=args.workers<=4:
        raise ValueError("Use one to four workers")
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k]="1"
    run(args.workers)
