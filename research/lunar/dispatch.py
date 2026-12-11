"""Frozen opening/closing controller assignments on an independent base-grid suite."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .credit_study import file_hash, freeze_json, read_csv
from .env import BatchEnv
from .evaluate import uniforms_for, write_csv
from .extension_analysis import bootstrap_plan, estimate
from .hybrid import GuidedEnv, load as load_guided
from .learn import load_policy
from .maps import digest, load_pool
from .study import SEEDS


OUT = Path("results/extension/dispatch")
MAPS = Path("data/extension/dispatch16.npz")
TERRAIN_SHA = "31f87ad1b3bb5e5ff689f486b608310262c2914cb070ca539096dd10161542ea"
DRAW = 284119
LIMIT = 128
PRIMITIVES = ("full", "guided", "frontier", "random")
# Each mission executes the first policy for the first k active ticks, then the second.
SCHEDULE = {
    "full": ("full", LIMIT, "full"), "frontier": ("frontier", LIMIT, "frontier"),
    "guided": ("guided", LIMIT, "guided"),
    "full16_frontier": ("full", 16, "frontier"), "frontier112_full": ("frontier", 112, "full"),
    "random16_frontier": ("random", 16, "frontier"), "full16_guided": ("full", 16, "guided"),
}
PAIRS = (
    ("full16_guided", "full"), ("full16_guided", "guided"), ("full16_guided", "full16_frontier"),
    ("full16_frontier", "frontier112_full"), ("full16_frontier", "random16_frontier"),
    ("full16_frontier", "frontier"), ("random16_frontier", "frontier"),
    ("full16_frontier", "full"), ("guided", "frontier"),
)
ENDPOINTS = ("complete", "coverage_auc", "coverage", "coverage_t16", "undelivered_fraction",
             "steps", "active_after112", "full_ticks", "guided_ticks", "frontier_ticks", "random_ticks")
PLAN = {"terrain": MAPS.as_posix(), "terrain_sha256": TERRAIN_SHA, "draw_seed": DRAW,
        "horizon": LIMIT, "team_size": 3, "fixed_frontier_q": 12, "controllers": SCHEDULE,
        "seeds": SEEDS, "primary": ["full16_guided", "full", "complete"],
        "published_pairs": PAIRS, "published_metrics": ENDPOINTS,
        "action_stream": "One fresh per-map stream; use the absolute tick for every active stochastic controller.",
        "selection": "Original frozen best-validation actors at the base scale. No dispatch or switch tuning.",
        "analysis": "Use shared 200 map IDs and five paired training seeds. Fixed controllers run once. "
                    "Compute 10,000 paired crossed map/seed percentile bootstrap intervals; "
                    "use only map variation for fixed methods. Report timeout gaps separately among timed-out missions.",
        "interpretation": "Late scheduled dispatch is censored when frontier completes by tick 112."}


def controllers(method):
    first, _, last = SCHEDULE[method]
    return {first, last}


def seeds_for(method):
    return SEEDS if controllers(method) & {"full", "guided"} else (0,)


def checkpoint(kind, seed):
    if kind == "full":
        return Path("results/runs/base/full") / str(seed) / "best.pt"
    if kind == "guided":
        return Path("results/extension/hybrid/runs/base") / str(seed) / "best.pt"
    raise ValueError(kind)


def load_actors(method, seed):
    policies = {}
    if "full" in controllers(method):
        policies["full"] = load_policy(checkpoint("full", seed))
    if "guided" in controllers(method):
        policies["guided"], info = load_guided(checkpoint("guided", seed))
        if (info["scale"], info["q"], info["seed"]) != ("base", 12, seed):
            raise ValueError("Incorrect planner-guided actor")
    return policies


def masked_random(mask, u):
    weights = mask / mask.sum(-1, keepdims=True)
    cdf = weights.cumsum(-1)
    cdf[..., -1] = 1.
    return (u[..., None] >= cdf).sum(axis=-1).astype(np.int32)


def rollout(maps, method, actors, *, batch=50, seed=DRAW):
    first, split, last = SCHEDULE[method]
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start + batch]
        n = len(chunk)
        draws = uniforms_for(seed, range(start, start+n), LIMIT, 3)
        env = GuidedEnv(n, q=12, horizon=LIMIT) if "guided" in controllers(method) else BatchEnv(n, horizon=LIMIT)
        with env:
            env.reset(chunk)
            target = env.state()["target"].astype(np.float64)
            active = np.ones(n, dtype=bool)
            area = np.zeros(n)
            exposure = {kind: np.zeros(n, dtype=np.int32) for kind in PRIMITIVES}
            after16 = np.ones(n)
            alive112 = np.zeros(n, dtype=bool)
            for t in range(LIMIT):
                kind = first if t < split else last
                if kind == "frontier":
                    actions = env.heuristic(12)
                elif kind == "guided":
                    local, mask = env.local()
                    actions = actors[kind].act(local, mask, uniforms=draws[t])
                else:
                    # Bypass proposal features on primitive-policy or masked-random ticks.
                    local, mask = BatchEnv.local(env)
                    actions = (masked_random(mask, draws[t]) if kind == "random"
                               else actors[kind].act(local, mask, uniforms=draws[t]))
                exposure[kind] += active
                _, done = env.step(actions)
                active = ~done
                coverage = env.state()["delivered"] / target
                area += coverage
                if t == 15:
                    after16 = coverage.copy()
                if t == 111:
                    alive112 = active.copy()
                if done.all():
                    area += (LIMIT-t-1)*coverage
                    break
            final = env.metrics()
            np.testing.assert_allclose(area / LIMIT, final["coverage_auc"], atol=1.e-12, rtol=0)
            np.testing.assert_array_equal(sum(exposure.values()), final["steps"])
            for lane, terrain in enumerate(chunk):
                gap = 1 - final["coverage"][lane]
                timeout = int(final["complete"][lane] == 0)
                rows.append({"map": start+lane, "map_hash": digest(terrain),
                             **{k: float(v[lane]) for k, v in final.items()},
                             "coverage_t16": after16[lane], "active_after112": int(alive112[lane]),
                             "undelivered_fraction": gap, "timeout": timeout,
                             "timeout_undelivered_fraction": gap if timeout else "",
                             **{f"{k}_ticks": int(v[lane]) for k, v in exposure.items()}})
    return rows


def seal(maps):
    if maps.shape != (200,16,16) or digest(maps) != TERRAIN_SHA:
        raise ValueError("Dispatch terrain differs from the independent frozen suite")
    identifiers = {digest(m) for m in maps}
    if len(identifiers) != 200:
        raise ValueError("Duplicate dispatch terrain")
    for path in sorted(Path("data").rglob("*.npz")):
        if path == MAPS:
            continue
        other = load_pool(path)
        if other.shape[1:] == (16, 16) and not identifiers.isdisjoint(digest(m) for m in other):
            raise ValueError(f"Dispatch terrain duplicates a previous split in {path}")
    selected = []
    for kind in ("full", "guided"):
        for seed in SEEDS:
            path = checkpoint(kind, seed)
            marker = json.loads((path.parent / "complete.json").read_text())
            if marker["seed"] != seed or marker["joint_steps"] != 1_048_576:
                raise ValueError(f"Training incomplete in {path.parent}")
            best = max(read_csv(path.parent / "validation.csv")[1:], key=lambda r: float(r["coverage_auc"]))
            actor = torch.load(path, weights_only=True, map_location="cpu")
            if (actor["seed"], actor["steps"], actor["validation_auc"]) != (
                    seed, int(best["steps"]), float(best["coverage_auc"])):
                raise ValueError(f"Inconsistent selected checkpoint {path}")
            selected.append({"kind": kind, "seed": seed, "steps": actor["steps"],
                             "path": path.as_posix(), "sha256": file_hash(path)})
    freeze_json(OUT / "seal.json", {"plan_sha256": file_hash(OUT/"plan.json"), "actors": selected})


def run():
    torch.set_num_threads(1)
    maps = load_pool(MAPS)
    seal(maps)
    for method in SCHEDULE:
        for seed in seeds_for(method):
            path = OUT / "episodes" / method / f"{seed}.csv"
            if not path.exists():
                rows = rollout(maps, method, load_actors(method, seed))
                write_csv(path, rows)
        print("evaluated", method, flush=True)
    summarize()


def summarize():
    ids = [digest(m) for m in load_pool(MAPS)]
    values, means, paired, timeout_rows = {}, [], [], []
    for method in SCHEDULE:
        by_metric = {k: [] for k in (*ENDPOINTS, "timeout")}
        for seed in seeds_for(method):
            rows = read_csv(OUT / "episodes" / method / f"{seed}.csv")
            if [int(r["map"]) for r in rows] != list(range(200)) or [r["map_hash"] for r in rows] != ids:
                raise ValueError(f"Unmatched maps for {method}, seed {seed}")
            for key in by_metric:
                by_metric[key].append(np.array([float(r[key]) for r in rows]))
        values[method] = {k: np.stack(v) for k, v in by_metric.items()}
        for key in ENDPOINTS:
            means.append(dict(method=method, metric=key, **estimate(values[method][key])))
        gap = values[method]["undelivered_fraction"]
        fails = values[method]["timeout"]
        map_w, seed_w, _ = bootstrap_plan(*gap.shape)
        boot_gaps = ((gap @ map_w)*seed_w).sum(0)
        boot_fails = ((fails @ map_w)*seed_w).sum(0)
        valid = boot_fails > 0
        low, high = np.percentile(boot_gaps[valid]/boot_fails[valid], [2.5,97.5]) if valid.any() else ("","")
        timeout_rows.append(dict(method=method, timeouts=int(fails.sum()), episodes=fails.size,
                                 mean_gap=gap.sum()/fails.sum() if fails.any() else "",
                                 cross_low=low, cross_high=high, valid_resamples=int(valid.sum())))
    # Matched openers must have identical physical prefixes on every paired map.
    for a,b in (("full", "full16_frontier"), ("full", "full16_guided"), ("frontier", "frontier112_full")):
        np.testing.assert_array_equal(np.broadcast_to(values[a]["coverage_t16"], values[b]["coverage_t16"].shape),
                                      values[b]["coverage_t16"])
    for a,b in PAIRS:
        for key in ENDPOINTS:
            paired.append(dict(contrast=f"{a}_minus_{b}", metric=key,
                               **estimate(values[a][key] - values[b][key])))
    write_csv(OUT / "summary.csv", means)
    write_csv(OUT / "contrasts.csv", paired)
    write_csv(OUT / "timeout_gaps.csv", timeout_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan","run","summarize"])
    args = parser.parse_args()
    freeze_json(OUT / "plan.json", PLAN)
    if args.action == "run":
        run()
    elif args.action == "summarize":
        summarize()


if __name__ == "__main__":
    main()
