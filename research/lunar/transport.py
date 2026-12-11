"""Cross actor access to messages with the lander's acceptance of second-hand evidence."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .env import METRICS
from .evaluate import evaluate, uniforms_for, write_csv
from .learn import load_policy
from .maps import load_pool
from .transport_env import TransportBatch

OUT = Path("results/extension/transport")
SEEDS = (11, 22, 33, 44, 55)
DRAW = 993017
SCALES = {"base": ("confirm16", 128), "large": ("confirm64", 512)}
VISIBILITY = ("read", "blind")
ACCEPTANCE = ("full_packet", "personal_only")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(scale, method, seed):
    torch.set_num_threads(1)
    pool_name, horizon = SCALES[scale]
    pool_path = Path("data/extension") / (pool_name + ".npz")
    maps = load_pool(pool_path)
    if len(maps) != 200:
        raise ValueError("the confirmation experiment requires the 200-map frozen pool")
    checkpoint = Path("results/runs") / scale / method / str(seed) / "best.pt"
    checkpoint_hash = file_hash(checkpoint)
    policy = load_policy(checkpoint)
    rows = []
    for visibility in VISIBILITY:
        blackout = visibility == "blind"
        pair = []
        for start in range(0, len(maps), 50):
            group = maps[start : start + 50]
            uniforms = uniforms_for(DRAW, range(start, start + len(group)), horizon, 3)
            with TransportBatch(group, horizon, blackout=blackout) as batch:
                for u in uniforms:
                    local, mask = batch.local()
                    done = batch.step(policy.act(local, mask, uniforms=u))
                    if done.all():
                        break
                pair.append(batch.metrics())
        paired = np.concatenate(pair)
        # Compare every ordinary episode and every metric against the separately
        # compiled historical release. Actor inference uses identical batch sizes.
        original = evaluate(
            pool_path,
            checkpoint,
            horizon=horizon,
            blackout=blackout,
            seed=DRAW,
            batch=50,
        )
        expected = np.array([[r[m] for m in METRICS] for r in original])
        np.testing.assert_allclose(paired[:, 0], expected, atol=1e-10, rtol=0)
        if np.any(paired[:, 1, 0] > paired[:, 0, 0] + 1e-12):
            raise ValueError(
                "a restricted lander's coverage area exceeded full transport"
            )
        if np.any(paired[:, 1, 8] != 0) or not np.isfinite(paired).all():
            raise ValueError("ill-formed transport endpoint")
        for j, (r, row) in enumerate(zip(original, paired)):
            for acceptance, values in zip(ACCEPTANCE, row):
                rows.append(
                    dict(
                        scale=scale,
                        method=method,
                        seed=seed,
                        map=j,
                        map_hash=r["map_hash"],
                        visibility=visibility,
                        acceptance=acceptance,
                        draw_seed=DRAW,
                        checkpoint_sha256=checkpoint_hash,
                        canonical_verified=1,
                        **dict(zip(METRICS, values)),
                    )
                )
    write_csv(OUT / "raw" / scale / method / f"{seed}.csv", rows)
    print(scale, method, seed, len(rows), "rows verified", flush=True)


def summarize():
    seed_means, seed_contrasts, estimates = [], [], []
    seed_effects, auc_by_map = {}, {}
    expected_maps = {}
    expected_checkpoints = {}
    for scale, (pool, _) in SCALES.items():
        maps = load_pool(Path("data/extension") / (pool + ".npz"))
        expected_maps[scale] = [hashlib.sha256(m).hexdigest() for m in maps]
    for scale, method, seed in itertools.product(SCALES, ("full", "shared"), SEEDS):
        key = (scale, method, seed)
        checkpoint = Path("results/runs") / scale / method / str(seed) / "best.pt"
        expected_checkpoints[key] = file_hash(checkpoint)
        with (OUT / "raw" / scale / method / f"{seed}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        groups = {}
        for vis, acc in itertools.product(VISIBILITY, ACCEPTANCE):
            chunk = [
                r for r in rows if (r["visibility"], r["acceptance"]) == (vis, acc)
            ]
            if [r["map_hash"] for r in chunk] != expected_maps[scale] or [
                int(r["map"]) for r in chunk
            ] != list(range(200)):
                raise ValueError(
                    f"invalid paired terrain cohort at {key}, {vis}, {acc}"
                )
            if any(
                (
                    r["scale"],
                    r["method"],
                    int(r["seed"]),
                    int(r["draw_seed"]),
                    int(r["canonical_verified"]),
                    r["checkpoint_sha256"],
                )
                != (*key, DRAW, 1, expected_checkpoints[key])
                for r in chunk
            ):
                raise ValueError(
                    "mismatched checkpoint, seed, draw or verification status"
                )
            vals = np.array([[float(r[name]) for name in METRICS] for r in chunk])
            if not np.isfinite(vals).all():
                raise ValueError("nonfinite metrics")
            groups[vis, acc] = vals
            seed_means.append(
                dict(
                    scale=scale,
                    method=method,
                    seed=seed,
                    visibility=vis,
                    acceptance=acc,
                    maps=200,
                    **dict(zip(METRICS, vals.mean(axis=0))),
                )
            )
        if len(rows) != 800:
            raise ValueError("unmatched mechanism cells")
        read_full, read_direct = (
            groups["read", "full_packet"],
            groups["read", "personal_only"],
        )
        blind_full, blind_direct = (
            groups["blind", "full_packet"],
            groups["blind", "personal_only"],
        )
        paired = {
            "transport_given_read": read_full - read_direct,
            "transport_given_blind": blind_full - blind_direct,
            "reading_given_full": read_full - blind_full,
            "reading_given_personal": read_direct - blind_direct,
            "transport_main": (read_full - read_direct + blind_full - blind_direct) / 2,
            "reading_main": (read_full - blind_full + read_direct - blind_direct) / 2,
            "interaction": (read_full - read_direct) - (blind_full - blind_direct),
        }
        for label, sample in paired.items():
            mean = sample.mean(axis=0)
            seed_effects[scale, method, seed, label] = mean
            auc_by_map[scale, method, seed, label] = sample[
                :, METRICS.index("coverage_auc")
            ]
            seed_contrasts.append(
                dict(
                    scale=scale,
                    method=method,
                    seed=seed,
                    contrast=label,
                    maps=200,
                    **dict(zip(METRICS, mean)),
                )
            )
    weights = np.array(list(itertools.product(range(5), repeat=5)))
    # The same map draw is used for every seed in a replicate, retaining the
    # crossed experimental design and within-map / within-seed arm pairings.
    rng = np.random.default_rng(993019)
    seed_weights = rng.multinomial(5, [1 / 5] * 5, size=10000) / 5
    map_weights = rng.multinomial(200, [1 / 200] * 200, size=10000) / 200
    joint_intervals = []
    for scale, method, label in itertools.product(
        SCALES, ("full", "shared", "full_minus_shared"), paired
    ):
        if method == "full_minus_shared":
            samples = [
                seed_effects[scale, "full", s, label]
                - seed_effects[scale, "shared", s, label]
                for s in SEEDS
            ]
            auc_sample = [
                auc_by_map[scale, "full", s, label]
                - auc_by_map[scale, "shared", s, label]
                for s in SEEDS
            ]
        else:
            samples = [seed_effects[scale, method, s, label] for s in SEEDS]
            auc_sample = [auc_by_map[scale, method, s, label] for s in SEEDS]
        samples = np.array(samples)
        map_means = np.einsum("bs,sm->bm", seed_weights, np.array(auc_sample))
        boot = np.einsum("bm,bm->b", map_weights, map_means)
        joint_low, joint_high = np.percentile(boot, [2.5, 97.5])
        joint_intervals.append(
            {
                "scale": scale,
                "method": method,
                "contrast": label,
                "metric": "coverage_auc",
                "mean": np.mean(auc_sample),
                "ci_low": joint_low,
                "ci_high": joint_high,
                "n_seeds": 5,
                "paired_maps": 200,
                "replicates": len(boot),
                "rng": 993019,
            }
        )
        lo, hi = np.percentile(samples[weights].mean(axis=1), [2.5, 97.5], axis=0)
        for k, metric in enumerate(METRICS):
            estimates.append(
                {
                    "scale": scale,
                    "method": method,
                    "contrast": label,
                    "metric": metric,
                    "mean": samples[:, k].mean(),
                    "ci_low": lo[k],
                    "ci_high": hi[k],
                    "n_seeds": 5,
                    "paired_maps": 200,
                }
            )
    write_csv(OUT / "seed_means.csv", seed_means)
    write_csv(OUT / "seed_contrasts.csv", seed_contrasts)
    write_csv(OUT / "contrasts.csv", estimates)
    write_csv(OUT / "seed_map_auc_intervals.csv", joint_intervals)
    meta = {
        "frozen_full_and_shared_checkpoints": len(expected_checkpoints),
        "draw_seed": DRAW,
        "seeds": list(SEEDS),
        "maps_per_scale": 200,
        "scales": list(SCALES),
        "factorial_outcomes": 16000,
        "paired_physical_trajectories": 8000,
        "canonical_parity_episodes": 8000,
        "metrics_per_parity_check": len(METRICS),
        "confidence_unit": "matched training seeds; 3125 ordered resamples; fixed 200 terrains",
        "sensitivity_interval": "10000 crossed map-and-seed bootstrap replicates for coverage area",
        "terrain_archives": {
            pool: file_hash(Path("data/extension") / (pool + ".npz"))
            for pool, _ in SCALES.values()
        },
    }
    (OUT / "audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scales", nargs="+", choices=SCALES, default=list(SCALES))
    p.add_argument(
        "--methods", nargs="+", choices=["full", "shared"], default=["full", "shared"]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize()
    else:
        for scale, method, seed in itertools.product(
            args.scales, args.methods, args.seeds
        ):
            run(scale, method, seed)


if __name__ == "__main__":
    main()
