"""Describe three policies on the same observations visited by each trained primitive actor."""
import json
from pathlib import Path

import numpy as np
import torch

from .decision_experiment import PRIMITIVE, Tables, actor, checkpoint, file_sha, pick, probabilities, table_path
from .env import BatchEnv
from .evaluate import uniforms_for, write_csv
from .maps import digest, load_pool


OUT = Path("results/decision/behavior")
MAPS = Path("data/val64.npz")
DRAW = 61529
POLICIES = ("trained", "compressed", "reset")
ACTIONS = ("left", "right", "forward", "send")
METRICS = (*ACTIONS, "forward_given_motor", "turn_given_motor")
BINS = ("all", "front_blocked", "front_unblocked", "front_unblocked_near", "front_unblocked_far",
        "send_direct_empty", "send_direct_low", "send_direct_high",
        "send_peer_only_empty", "send_peer_only_low", "send_peer_only_high")


def bins(local, mask, live):
    blocked = local[..., 86] > .5
    distance = np.rint(np.abs(local[..., 75:77]) * 63).sum(axis=-1)
    lander = local[..., 81] > .5
    payload = local[..., 83]  # b/(b+12): .5 corresponds exactly to a 12-cell backlog.
    eligible = mask[..., 3]
    groups = [np.ones_like(blocked), blocked, ~blocked, (~blocked) & (distance < 16),
              (~blocked) & (distance >= 16)]
    for link in (lander, ~lander):
        for amount in (payload==0, (payload>0)&(payload<.5), payload>=.5):
            groups.append(eligible & link & amount)
    return np.stack(groups, axis=-1) & live[:,None,None]


def formatted(seed, map_id, map_hash, counts, mass):
    rows = []
    for j, label in enumerate(BINS):
        n = int(counts[j])
        r = dict(seed=seed, map=map_id, map_hash=map_hash, bin=label, rover_observations=n)
        for i, action in enumerate(ACTIONS):
            r[f"actual_{action}"] = int(mass[j,3,i])
        for p, policy in enumerate(POLICIES):
            weights = mass[j,p]
            for i, action in enumerate(ACTIONS):
                r[f"{policy}_{action}"] = weights[i]/n if n else None
            motor = weights[:3].sum()
            r[f"{policy}_forward_given_motor"] = weights[2]/motor if motor else None
            r[f"{policy}_turn_given_motor"] = weights[:2].sum()/motor if motor else None
        rows.append(r)
    return rows


def run_seed(seed, maps):
    trained, reset = actor("primitive",seed), actor("primitive",seed,trained=False)
    distilled = table_path("primitive",seed)
    with np.load(distilled) as d:
        compressed = Tables("primitive", d["sums"], d["counts"])
    counts = np.zeros((len(maps),len(BINS)),dtype=np.int64)
    # Last controller slot holds sampled action counts for the driving actor.
    mass = np.zeros((len(maps),len(BINS),4,4),dtype=np.float64)
    with BatchEnv(len(maps), horizon=512) as env:
        env.reset(maps)
        live = np.ones(len(maps),dtype=bool)
        for u in uniforms_for(DRAW, range(len(maps)), 512, 3):
            local, mask = env.local()
            pt = probabilities(trained,local,mask)
            actions = pick(pt,u)
            queried = [pt, compressed.probabilities(local,mask), probabilities(reset,local,mask)]
            normalized = [p/p.sum(axis=-1,keepdims=True) for p in queried]
            normalized.append(np.eye(4)[actions])
            group = bins(local,mask,live)
            counts += group.sum(axis=1)
            mass += np.einsum("bng,bnpa->bgpa",group,np.stack(normalized,axis=2))
            _,done = env.step(actions)
            live = ~done
            if not live.any():
                break
        steps = env.metrics()["steps"]
    np.testing.assert_array_equal(counts[:,0],steps.astype(int)*3)
    np.testing.assert_array_equal(counts[:,0],counts[:,1]+counts[:,2])
    np.testing.assert_array_equal(counts[:,2],counts[:,3]+counts[:,4])
    np.testing.assert_allclose(mass.sum(axis=-1),np.repeat(counts[...,None],4,axis=-1),atol=1e-7)
    by_map = []
    for i, terrain in enumerate(maps):
        by_map.extend(formatted(seed,i,digest(terrain),counts[i],mass[i]))
    by_seed = formatted(seed,"all","",counts.sum(axis=0),mass.sum(axis=0))
    return by_map,by_seed,dict(seed=seed, trained_sha256=file_sha(checkpoint("primitive",seed)),
                               compressed_sha256=file_sha(distilled))


def describe(rows):
    summary = []
    for group in BINS:
        included = [r for r in rows if r["bin"]==group and r["rover_observations"]]
        for metric in METRICS:
            desc = dict(bin=group, measure=metric, seeds=len(included),
                        rover_observations=sum(r["rover_observations"] for r in included))
            vals = {policy:np.array([r[f"{policy}_{metric}"] for r in included]) for policy in POLICIES}
            vals.update({f"trained_minus_{p}":vals["trained"]-vals[p] for p in ("compressed","reset")})
            for name,x in vals.items():
                desc[f"{name}_mean"] = x.mean() if x.size else None
                desc[f"{name}_min"] = x.min() if x.size else None
                desc[f"{name}_max"] = x.max() if x.size else None
            summary.append(desc)
    return summary


def main():
    torch.set_num_threads(1)
    maps = load_pool(MAPS)
    if maps.shape!=(48,64,64):
        raise ValueError("Expected the original 48 validation maps")
    maps_rows,seeds_rows,models=[],[],[]
    for seed in PRIMITIVE:
        details, means, metadata = run_seed(seed,maps)
        maps_rows.extend(details); seeds_rows.extend(means); models.append(metadata)
    write_csv(OUT/"map_bins.csv",maps_rows)
    write_csv(OUT/"seed_bins.csv",seeds_rows)
    write_csv(OUT/"summary.csv",describe(seeds_rows))
    audit = dict(pool=MAPS.as_posix(), terrain_sha256=digest(maps), maps=len(maps), horizon=512,
                 draw_seed=DRAW, driving_policy="trained", queried=POLICIES, models=models,
                 episodes=len(maps)*len(PRIMITIVE),
                 decisions=sum(r["rover_observations"] for r in seeds_rows if r["bin"]=="all"),
                 aggregation="For each seed, pool observations from the 48 trained-policy trajectories. "
                 "Motor probabilities divide summed forward or turn mass by summed three-action motor mass. "
                 "Summary means and paired min/max weight the ten seeds equally.",
                 bins="Front blocked is private static terrain/boundary flag 86 (rovers excluded); far means "
                 "Manhattan distance >=16 on an unblocked front. Send bins require eligible broadcast; peer_only "
                 "means there is no direct lander link. Empty=0, low=1-11 and high=12+ unacknowledged cells.")
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(f"Profiled {audit['decisions']} matched rover observations on {audit['episodes']} validation episodes")


if __name__ == "__main__":
    main()
