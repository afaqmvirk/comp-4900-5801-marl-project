"""Validation-selected lifetime/knowledge handoffs and equal-action-budget team-size tests."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .env import BatchEnv
from .evaluate import uniforms_for, write_csv
from .extension_maps import DATA, DRAW_SEED
from .learn import load_policy
from .maps import digest, load_pool
from .study import SEEDS


ROOT = Path("results/extension")
SCALES = {"base": (16,128,12), "large": (64,512,32)}
CLOCK = {"clock12":.125,"clock25":.25,"clock50":.5,"clock75":.75}
KNOWLEDGE = {"map65":.65,"map80":.8,"map90":.9}
CANDIDATES = tuple(CLOCK)+tuple(KNOWLEDGE)
# Local vector is two sets of nine 4-channel blocks, then scalar[12].
KNOWN_SHARE = 2*9*4+12
LEVELS = np.array([.5,.9,.95,.99,1.0])


def pool_path(scale, validation=False):
    side = SCALES[scale][0]
    if validation:
        return Path("data")/("val.npz" if scale=="base" else "val64.npz")
    return DATA/f"confirm{side}.npz"


def switch_flags(rule, t, horizon, observed, already):
    if rule in CLOCK:
        return np.full_like(already,t>=horizon*CLOCK[rule])
    return already | (observed[...,KNOWN_SHARE]>=KNOWLEDGE[rule])


def evaluate_runs(scale, seed, rule, *, validation=False, reverse=False, n=3, horizon=None,
                  nested_team_draws=False):
    side, standard_horizon, q = SCALES[scale]
    horizon = horizon or standard_horizon
    pool = load_pool(pool_path(scale,validation))
    policy = None if rule=="frontier" else load_policy(Path("results/runs")/scale/"full"/str(seed)/"best.pt")
    outputs = []
    for start in range(0,len(pool),50):
        maps = pool[start:start+50]
        b = len(maps)
        draw_width = 5 if nested_team_draws else n
        draws = uniforms_for(1729 if validation else DRAW_SEED, np.arange(start,start+b),
                             horizon,draw_width)[:,:,:n]
        with BatchEnv(b,team_size=n,horizon=horizon) as env:
            env.reset(maps)
            switched = np.zeros((b,n),bool)
            active = np.ones(b,bool)
            planner_steps = np.zeros(b,int)
            time_to = np.full((b,len(LEVELS)),horizon,int)
            attained = np.zeros((b,len(LEVELS)),bool)
            for t in range(horizon):
                if rule=="frontier":
                    planner = np.ones_like(switched)
                elif rule=="full":
                    planner = np.zeros_like(switched)
                else:
                    local, mask = env.local()
                    switched = switch_flags(rule,t,horizon,local,switched)
                    planner = ~switched if reverse else switched
                if planner.all():
                    actions = env.heuristic(q)
                elif not planner.any():
                    if rule=="full":
                        local, mask = env.local()
                    actions = policy.act(local,mask,uniforms=draws[t])
                else:
                    actions = np.where(planner,env.heuristic(q),policy.act(local,mask,uniforms=draws[t]))
                planner_steps += active*planner.sum(axis=1)
                _,done = env.step(actions)
                state = env.state()
                coverage = state["delivered"]/state["target"]
                reached = coverage[:,None]>=LEVELS
                time_to[reached & ~attained] = t+1
                attained |= reached
                active = ~done
                if done.all():
                    break
            metrics = env.metrics()
            for i, terrain in enumerate(maps):
                row = {"map":start+i,"map_hash":digest(terrain),
                       **{k:float(v[i]) for k,v in metrics.items()},
                       "planner_action_share":float(planner_steps[i]/(n*metrics["steps"][i]))}
                for j, level in enumerate(LEVELS):
                    percent = int(round(level*100))
                    row[f"hit{percent}"] = int(attained[i,j])
                    row[f"time{percent}"] = int(time_to[i,j])
                outputs.append(row)
    return outputs


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run_file(path, scale, seed, rule, **kwargs):
    if path.exists():
        return read(path)
    rows = evaluate_runs(scale,seed,rule,**kwargs)
    write_csv(path,rows)
    return rows


def validate():
    scores = []
    selected = []
    for scale in SCALES:
        for rule in CANDIDATES:
            measurements = []
            for seed in SEEDS:
                path = ROOT/"handoff"/"validation"/scale/rule/f"{seed}.csv"
                measurements.extend(run_file(path,scale,seed,rule,validation=True))
            score = {"scale":scale,"rule":rule}
            for key in ("complete","coverage_auc","coverage","planner_action_share"):
                score[key] = float(np.mean([float(row[key]) for row in measurements]))
            scores.append(score)
        keys = ("complete","coverage_auc") if scale=="base" else ("coverage_auc","coverage")
        choices = [row for row in scores if row["scale"]==scale]
        best = max(choices,key=lambda row:tuple(row[k] for k in keys))
        selected.append(best)
        print("selected", best, flush=True)
    write_csv(ROOT/"handoff"/"validation_scores.csv",scores)
    write_csv(ROOT/"handoff"/"selected.csv",selected)


def confirm():
    for choice in read(ROOT/"handoff"/"selected.csv"):
        scale, rule = choice["scale"],choice["rule"]
        for seed in SEEDS:
            for label in ("full","frontier","selected","reverse"):
                path = ROOT/"handoff"/"confirm"/scale/label/f"{seed}.csv"
                run_file(path,scale,seed,label if label in ("full","frontier") else rule,reverse=label=="reverse")
        print("confirmed handoffs",scale,flush=True)


def team_budgets():
    for scale, fixed_ticks in (("base",120),("large",480)):
        for n in (2,3,4,5):
            limits = sorted({fixed_ticks,3*fixed_ticks//n})
            for horizon in limits:
                for kind in ("full","frontier"):
                    for seed in SEEDS if kind=="full" else (0,):
                        path = ROOT/"teams"/scale/f"n{n}_t{horizon}"/kind/f"{seed}.csv"
                        run_file(path,scale,seed,kind,n=n,horizon=horizon,nested_team_draws=True)
            print("confirmed team budgets",scale,n,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["validate","confirm","teams"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="validate":
        validate()
    elif args.stage=="confirm":
        confirm()
    else:
        team_budgets()


if __name__=="__main__":
    main()
