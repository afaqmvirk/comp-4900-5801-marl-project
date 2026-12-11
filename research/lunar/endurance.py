"""Observe delivery and completion on 100 fresh terrains at two announced deadlines."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .env import BatchEnv
from .evaluate import uniforms_for, write_csv
from .learn import load_policy
from .maps import load_pool

OUT = Path("results/extension/endurance")
MAPS = Path("data/extension/endurance64.npz")
SEEDS = (11, 22, 33, 44, 55)
PREFIXES = (512, 1024, 2048, 4096, 8192)
LEVELS = (90, 95, 99, 100)
DRAW = 102227
PRIMARY = ("full", "frontier", "guided")
CONTROLS = ("uniform", "prior", "frontier128")
LEARNED = ("full", "guided")


def checkpoint(method, seed):
    if method == "full":
        return Path("results/runs/large/full") / str(seed) / "best.pt"
    if method == "guided":
        return Path("results/extension/hybrid/runs/large") / str(seed) / "best.pt"
    return None


def outcomes(
    maps, method, policy, horizon, *, batch_size=50, prefixes=PREFIXES, draw_seed=DRAW
):
    from .hybrid import OBS_DIM, PRIOR, GuidedEnv

    at = tuple(x for x in prefixes if x <= horizon)
    if not at or at[-1] != horizon:
        raise ValueError("include the horizon in the observed prefixes")
    rows, snapshots = [], []
    for start in range(0, len(maps), batch_size):
        chunk = maps[start : start + batch_size]
        n = len(chunk)
        ids = np.arange(start, start + n)
        deterministic = method in ("frontier", "frontier128")
        draws = None if deterministic else uniforms_for(draw_seed, ids, horizon, 3)
        env = (
            GuidedEnv(n, horizon=horizon, q=32)
            if method in ("guided", "uniform", "prior")
            else BatchEnv(n, horizon=horizon)
        )
        map_hashes = [hashlib.sha256(grid).hexdigest() for grid in chunk]
        with env:
            env.reset(chunk)
            target = env.state()["target"].astype(np.int64)
            first_hits = np.zeros((n, len(LEVELS)), dtype=np.int32)
            count_area = np.zeros(n, np.int64)
            finished = np.zeros(n, bool)
            delivered = np.zeros(n, np.int64)
            for t in range(1, horizon + 1):
                if not finished.all():
                    if deterministic:
                        actions = env.heuristic(128 if method == "frontier128" else 32)
                    else:
                        local, mask = env.local()
                        if method in ("uniform", "prior"):
                            weights = mask.astype(np.float64)
                            if method == "prior":
                                nominal = local[..., OBS_DIM + 4 : OBS_DIM + 8].astype(
                                    np.float64
                                )
                                weights *= np.exp(PRIOR * nominal)
                            cumulative = (
                                weights / weights.sum(axis=-1, keepdims=True)
                            ).cumsum(axis=-1)
                            cumulative[..., -1] = 1.0
                            actions = (draws[t - 1, ..., None] >= cumulative).sum(
                                axis=-1
                            )
                        else:
                            actions = policy.act(local, mask, uniforms=draws[t - 1])
                    _, finished = env.step(actions)
                    delivered = env.state()["delivered"]
                    crossing = 100 * delivered[:, None] >= target[:, None] * LEVELS
                    first_hits[(first_hits == 0) & crossing] = t
                count_area += delivered
                if t in at:
                    for i, map_id in enumerate(ids):
                        snapshots.append(
                            dict(
                                map=int(map_id),
                                map_hash=map_hashes[i],
                                tick=t,
                                coverage=delivered[i] / target[i],
                                coverage_auc=count_area[i] / (target[i] * t),
                                **{
                                    f"reached_{p}": int(first_hits[i, j] > 0)
                                    for j, p in enumerate(LEVELS)
                                },
                            )
                        )
            final = env.metrics()
            np.testing.assert_allclose(
                count_area / (horizon * target),
                final["coverage_auc"],
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_array_equal(
                (first_hits[:, -1] > 0), final["complete"].astype(bool)
            )
            for i, map_id in enumerate(ids):
                row = dict(
                    map=int(map_id),
                    map_hash=map_hashes[i],
                    horizon=horizon,
                    observed_steps=int(final["steps"][i]),
                    censored=int(first_hits[i, -1] == 0),
                    **{k: float(v[i]) for k, v in final.items()},
                )
                for j, p in enumerate(LEVELS):
                    # A blank event time plus an explicit flag distinguishes a
                    # missing event from one first observed at exactly the limit.
                    row[f"hit_{p}"] = int(first_hits[i, j]) if first_hits[i, j] else ""
                    row[f"hit_{p}_censored"] = int(first_hits[i, j] == 0)
                rows.append(row)
    return rows, snapshots


def run(method, seed):
    torch.set_num_threads(1)
    terrain = load_pool(MAPS)
    if terrain.shape != (100, 64, 64):
        raise ValueError("wrong endurance terrain split")
    path = checkpoint(method, seed)
    policy, actor_hash = None, ""
    if path is not None:
        if not (path.parent / "complete.json").is_file():
            raise ValueError(f"training has not completed for {path}")
        actor_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if method == "guided":
            from .hybrid import load

            policy, metadata = load(path)
            if metadata["scale"] != "large" or metadata["q"] != 32:
                raise ValueError("guided checkpoint uses an incompatible configuration")
        else:
            policy = load_policy(path)
    directory = OUT / "raw" / method / str(seed)
    for horizon in (512, 8192):
        rows, prefix = outcomes(terrain, method, policy, horizon)
        labels = {
            "method": method,
            "seed": seed,
            "announced_horizon": horizon,
            "draw_seed": DRAW,
            "checkpoint_sha256": actor_hash,
        }
        write_csv(
            directory / f"episodes_{horizon}.csv", [{**labels, **r} for r in rows]
        )
        write_csv(
            directory / f"prefixes_{horizon}.csv", [{**labels, **r} for r in prefix]
        )
        print(method, seed, horizon, "complete", flush=True)


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def capped_median(hits):
    """KM median under a single administrative censor time; 0 means unobserved."""
    times = sorted(int(t) for t in hits if t > 0)
    half = (len(hits) + 1) // 2
    return times[half - 1] if len(times) >= half else ""


def trace_guided():
    """Rebuild the lower-median successful mission from the first guided seed."""
    from .hybrid import GuidedEnv, load
    from .replay_check import verify

    torch.set_num_threads(1)
    horizon, seed = 8192, SEEDS[0]
    episodes = records(OUT / "raw" / "guided" / str(seed) / f"episodes_{horizon}.csv")
    finished = sorted(
        (r for r in episodes if r["hit_100"]),
        key=lambda r: (int(r["hit_100"]), int(r["map"])),
    )
    if not finished:
        raise ValueError("no completed guided mission to replay")
    reference = finished[(len(finished) - 1) // 2]
    map_id = int(reference["map"])
    grid = load_pool(MAPS)[map_id]
    if hashlib.sha256(grid).hexdigest() != reference["map_hash"]:
        raise ValueError("trace map disagrees with archived episode")
    path = checkpoint("guided", seed)
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["checkpoint_sha256"]:
        raise ValueError("trace checkpoint disagrees with archived episode")
    policy, _ = load(path)
    draws = uniforms_for(DRAW, [map_id], horizon, 3)
    frames = []
    with GuidedEnv(1, q=32, horizon=horizon) as env:
        env.reset(grid[None])
        for t, u in enumerate(draws, 1):
            start = env.state()
            local, mask = env.local()
            actions = policy.act(local, mask, uniforms=u)
            reward, done = env.step(actions)
            end = env.metrics()
            frames.append(
                {
                    "t": t,
                    "pos": start["pos"][0].tolist(),
                    "heading": start["heading"][0].tolist(),
                    "actions": actions[0].tolist(),
                    "coverage": float(end["coverage"][0]),
                    "relay_cells": int(end["relay_cells"][0]),
                    "sends": int(end["sends"][0]),
                    "team_reward": float(reward[0, 0, 0]),
                }
            )
            if done[0]:
                break
        state = env.state()
        final = {k: float(v[0]) for k, v in end.items()}
    recorded = {
        "map": map_id,
        "pool": MAPS.name,
        "terrain": grid.tolist(),
        "frames": frames,
        "horizon": horizon,
        "end_pos": state["pos"][0].tolist(),
        "end_heading": state["heading"][0].tolist(),
        "final_metrics": final,
        "draw_seed": DRAW,
        "checkpoint": path.as_posix(),
    }
    independent = verify(recorded)
    for k, val in independent.items():
        np.testing.assert_allclose(val, float(reference[k]), rtol=0, atol=1e-8)
    artifact = OUT / "guided_median_success.json.gz"
    payload = (json.dumps(recorded, separators=(",", ":")) + "\n").encode()
    artifact.write_bytes(gzip.compress(payload, mtime=0))
    # Reopen the exact archived payload and verify a second time.
    verify(json.loads(gzip.decompress(artifact.read_bytes())))
    evidence = dict(
        selection="lower median completion step among successes, ascending map ID tiebreak",
        method="guided",
        seed=seed,
        map=map_id,
        pool=MAPS.as_posix(),
        map_sha256=reference["map_hash"],
        checkpoint_sha256=reference["checkpoint_sha256"],
        artifact=artifact.name,
        artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        verified_joint_steps=len(frames),
        **independent,
    )
    (OUT / "guided_trace_verification.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(evidence), flush=True)


def summarize():
    map_hashes = [hashlib.sha256(g).hexdigest() for g in load_pool(MAPS)]
    cohorts, curves, median_rows, differences = {}, [], [], []
    totals = 0
    for method in (*PRIMARY, *CONTROLS):
        seeds = SEEDS if method in LEARNED else (0,)
        for horizon in (512, 8192):
            at = [t for t in PREFIXES if t <= horizon]
            hits_by_seed = []
            values = {}
            for seed in seeds:
                d = OUT / "raw" / method / str(seed)
                episodes = records(d / f"episodes_{horizon}.csv")
                if (
                    len(episodes) != 100
                    or [r["map_hash"] for r in episodes] != map_hashes
                ):
                    raise ValueError(f"endurance cohort mismatch: {d}")
                path = checkpoint(method, seed)
                actor_hash = (
                    hashlib.sha256(path.read_bytes()).hexdigest() if path else ""
                )
                if any(
                    (
                        r["method"],
                        int(r["seed"]),
                        int(r["announced_horizon"]),
                        int(r["draw_seed"]),
                        r["checkpoint_sha256"],
                    )
                    != (method, seed, horizon, DRAW, actor_hash)
                    for r in episodes
                ):
                    raise ValueError(f"incorrect endurance run provenance: {d}")
                totals += len(episodes)
                hits = np.array(
                    [[int(r[f"hit_{p}"] or 0) for p in LEVELS] for r in episodes]
                )
                censored = np.array(
                    [[int(r[f"hit_{p}_censored"]) for p in LEVELS] for r in episodes]
                )
                if not np.array_equal(censored, hits == 0) or np.any(
                    np.diff(np.where(hits > 0, hits, horizon + 1), axis=1) < 0
                ):
                    raise ValueError("inconsistent milestone event or censoring data")
                hits_by_seed.append(hits)
                for k, p in enumerate(LEVELS):
                    median_rows.append(
                        {
                            "method": method,
                            "announced_horizon": horizon,
                            "seed": seed,
                            "threshold": p,
                            "missions": len(hits),
                            "reached": sum(hits[:, k] > 0),
                            "censored": sum(hits[:, k] == 0),
                            "km_median_tick": capped_median(hits[:, k]),
                        }
                    )
                snapshots = records(d / f"prefixes_{horizon}.csv")
                if len(snapshots) != len(at) * len(episodes):
                    raise ValueError("incomplete checkpoints")
                for t in at:
                    chunk = sorted(
                        (r for r in snapshots if int(r["tick"]) == t),
                        key=lambda r: int(r["map"]),
                    )
                    if [r["map_hash"] for r in chunk] != map_hashes:
                        raise ValueError("wrong prefix terrain ids")
                    observed_complete = hits[:, -1]
                    restricted_time = np.where(
                        (observed_complete > 0) & (observed_complete <= t),
                        observed_complete,
                        t,
                    )
                    values.setdefault((t, "restricted_mean_steps"), []).append(
                        restricted_time
                    )
                    for col in (
                        "coverage",
                        "coverage_auc",
                        *(f"reached_{p}" for p in LEVELS),
                    ):
                        v = np.array([float(r[col]) for r in chunk])
                        if col.startswith("reached_"):
                            h = hits[:, LEVELS.index(int(col[8:]))]
                            np.testing.assert_array_equal(v, (h > 0) & (h <= t))
                        values.setdefault((t, col), []).append(v)
            hits = np.concatenate(hits_by_seed)
            for k, p in enumerate(LEVELS):
                median_rows.append(
                    {
                        "method": method,
                        "announced_horizon": horizon,
                        "seed": "pooled",
                        "threshold": p,
                        "missions": len(hits),
                        "reached": sum(hits[:, k] > 0),
                        "censored": sum(hits[:, k] == 0),
                        "km_median_tick": capped_median(hits[:, k]),
                    }
                )
            for (t, col), arrays in values.items():
                a = np.stack(arrays)
                cohorts[method, horizon, t, col] = a
                curves.append(
                    dict(
                        method=method,
                        announced_horizon=horizon,
                        tick=t,
                        metric=col,
                        n_maps=100,
                        n_seeds=len(seeds),
                        scope="primary"
                        if method in PRIMARY
                        else "post_observation_control",
                        **intervals(a, method not in LEARNED),
                    )
                )
    for method in (*PRIMARY, *CONTROLS):
        for col in ("coverage", "coverage_auc", "reached_100", "restricted_mean_steps"):
            delta = cohorts[method, 8192, 512, col] - cohorts[method, 512, 512, col]
            differences.append(
                dict(
                    comparison=method + "_long_launch_minus_short_launch",
                    tick=512,
                    metric=col,
                    **intervals(delta, method not in LEARNED),
                )
            )
    comparisons = [("full", "frontier"), ("guided", "frontier"), ("guided", "full")]
    comparisons.extend(("guided", control) for control in CONTROLS)
    for a, b in comparisons:
        for t in PREFIXES:
            for metric in (
                "coverage",
                "coverage_auc",
                "reached_100",
                "restricted_mean_steps",
            ):
                delta = cohorts[a, 8192, t, metric] - cohorts[b, 8192, t, metric]
                differences.append(
                    dict(
                        comparison=a + "_minus_" + b,
                        tick=t,
                        metric=metric,
                        **intervals(delta, False),
                    )
                )
    write_csv(OUT / "curves.csv", curves)
    write_csv(OUT / "milestones.csv", median_rows)
    write_csv(OUT / "contrasts.csv", differences)
    (OUT / "audit.json").write_text(
        json.dumps(
            {
                "episodes": totals,
                "distinct_terrains": len(map_hashes),
                "guided_checkpoints": 5,
                "full_checkpoints": 5,
                "planner": "Q32",
                "primary": PRIMARY,
                "post_observation_explanatory_controls": CONTROLS,
                "announced_deadlines": [512, 8192],
                "draw_seed": DRAW,
                "percent_thresholds": LEVELS,
                "long_deadline_prefixes": PREFIXES,
                "endurance_terrain_sha256": hashlib.sha256(load_pool(MAPS)).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )


@lru_cache(maxsize=2)
def resampling_weights(n, m):
    rng = np.random.default_rng(102229)
    wm = rng.multinomial(m, [1 / m] * m, size=10000) / m
    ws = rng.multinomial(n, [1 / n] * n, size=10000) / n
    exact = np.array(list(itertools.product(range(n), repeat=n)))
    return wm, ws, exact


def intervals(arr, fixed):
    # Keep identical map and seed draws for contrasts. A fixed planner has
    # one trajectory per map and consequently only a map-sampling interval.
    wm, ws, all_seeds = resampling_weights(*arr.shape)
    if fixed:
        cross = np.einsum("bm,m->b", wm, arr[0])
        seed_low = seed_high = ""
    else:
        seed_low, seed_high = np.percentile(
            arr.mean(axis=1)[all_seeds].mean(axis=1), [2.5, 97.5]
        )
        cross = np.einsum("bm,bm->b", wm, np.einsum("bs,sm->bm", ws, arr))
    low, high = np.percentile(cross, [2.5, 97.5])
    return {
        "mean": arr.mean(),
        "seed_low": seed_low,
        "seed_high": seed_high,
        "cross_low": low,
        "cross_high": high,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*PRIMARY, *CONTROLS),
        default=(*PRIMARY, *CONTROLS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        return summarize()
    if args.trace:
        return trace_guided()
    for method in args.methods:
        for seed in args.seeds if method in LEARNED else (0,):
            run(method, seed)


if __name__ == "__main__":
    main()
