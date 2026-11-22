"""Complete the 64×64 reward factorial and test deletion-only credit with shaping."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from .analyze import FRACTIONS, METRICS, interval, sensitivity
from .evaluate import evaluate, write_csv
from .maps import digest, load_pool
from .study import SEEDS


ROOT = Path("results/extension/credit")
BUDGET = 1_048_576
INTERVAL = 131_072
NEW = {"difference": ("difference", .75), "shaping": ("shaping", .75),
       "deletion_shaped": ("full", 1.)}
METHODS = ("shared", "difference", "shaping", "full", "deletion_shaped")
CONTRASTS = {
    "difference_main": {"full": .5, "difference": .5, "shaping": -.5, "shared": -.5},
    "shaping_main": {"full": .5, "shaping": .5, "difference": -.5, "shared": -.5},
    "interaction": {"full": 1, "shared": 1, "difference": -1, "shaping": -1},
    "full_minus_shared": {"full": 1, "shared": -1},
    "deletion_shaped_minus_full": {"deletion_shaped": 1, "full": -1},
    "difference_minus_shared": {"difference": 1, "shared": -1},
    "shaping_minus_shared": {"shaping": 1, "shared": -1},
}
PROTOCOL = {
    "objective": "Separate marginal delivery credit from discovery shaping on the original 64 by 64 mission.",
    "original_endpoints_reused": ["shared", "full"],
    "new_conditions": NEW, "seeds": SEEDS, "train_pool": "data/train64.npz",
    "validation_pool": "data/val64.npz", "validation_maps": 48,
    "horizon": 512, "team": 3, "training_steps_per_run": BUDGET,
    "validation_steps": list(range(INTERVAL, BUDGET + 1, INTERVAL)),
    "selection": "Maximum mean validation coverage_auc among eight post-update checkpoints, earliest on ties.",
    "confirmation": "200 new nominal 64 by 64 maps, pair terrain and action uniforms across conditions.",
    "primary": {"metric": "coverage_auc", "contrast": "difference_main"},
    "secondary_metrics": [m for m in METRICS if m != "coverage_auc"],
    "contrasts": CONTRASTS,
    "interval": "Paired percentile bootstrap over the five training seeds after averaging maps and action streams.",
    "sensitivity": "Independently resample terrain IDs and paired training seeds; also report exact paired sign-flip p.",
    "interpretation": "Difference and shaping main effects average both levels of the other factor. "
                      "deletion_shaped_minus_full isolates changing w from .75 to 1 holding shaping on. "
                      "Secondary contrasts and diagnostics are exploratory.",
}
POOL = Path("data/extension/confirm64.npz")
DRAW_SEED = 993017
DEPLOYMENT = {"maps": POOL.as_posix(), "draw_seed": DRAW_SEED, "rollouts_per_seed_map": 1,
              "seal": "Seal all 25 validation-selected actor hashes before the first confirmation rollout."}


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def freeze_json(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Frozen manifest differs from current inputs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(payload)


def run_path(method, seed):
    base = ROOT / "runs" if method in NEW else Path("results/runs/large")
    return base / method / str(seed)


def train_job(job):
    method, seed = job
    variant, weight = NEW[method]
    run = run_path(method, seed)
    run.mkdir(parents=True, exist_ok=True)
    marker = run / "complete.json"
    if marker.exists():
        if json.loads(marker.read_text()) != {"joint_steps": BUDGET, "seed": seed}:
            raise ValueError(f"Inconsistent run marker in {run}")
        return
    cmd = [sys.executable, "-m", "lunar.learn", "--train-pool", "data/train64.npz",
           "--val-pool", "data/val64.npz", "--output", str(run), "--seed", str(seed),
           "--variant", variant, "--weight", str(weight), "--steps", str(BUDGET),
           "--batch", "64", "--rollout", "32", "--minibatch", "1024", "--horizon", "512",
           "--eval-every", str(INTERVAL)]
    if (run / "last.pt").is_file():
        cmd.append("--resume")
    with (run / "console.txt").open("a", encoding="utf-8") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    if int(read_csv(run / "training.csv")[-1]["steps"]) != BUDGET:
        raise ValueError(f"Incomplete training in {run}")
    freeze_json(marker, {"seed": seed, "joint_steps": BUDGET})
    print(method, seed, "complete", flush=True)


def train_all(workers):
    freeze_json(ROOT / "protocol.json", PROTOCOL)
    tasks = [(method, seed) for seed in SEEDS for method in NEW]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(train_job, tasks))


def seal():
    """Match every training condition to the original and certify validation-only selection."""
    import torch

    freeze_json(ROOT / "protocol.json", PROTOCOL)
    freeze_json(ROOT / "deployment_plan.json", DEPLOYMENT)
    chosen = []
    trajectories = {}
    for seed in SEEDS:
        base = json.loads((run_path("shared", seed) / "run.json").read_text())
        for method in METHODS:
            variant, weight = NEW.get(method, (method, .75))
            run = run_path(method, seed)
            if json.loads((run / "complete.json").read_text()) != {"joint_steps": BUDGET, "seed": seed}:
                raise ValueError(f"Incomplete run in {run}")
            meta = json.loads((run / "run.json").read_text())
            cfg = meta["config"]
            if (cfg["variant"], cfg["weight"], cfg["seed"], cfg["steps"]) != (variant, weight, seed, BUDGET):
                raise ValueError(f"Unexpected training specification in {run}")
            different = {k for k, value in base["config"].items() if value != cfg[k]}
            if different - {"variant", "weight", "output", "resume", "train_pool", "val_pool"}:
                raise ValueError(f"Unmatched hyperparameters in {run}: {different}")
            if base["map_sha256"] != meta["map_sha256"]:
                raise ValueError(f"Unmatched training or validation map pool in {run}")
            if int(read_csv(run / "training.csv")[-1]["steps"]) != BUDGET:
                raise ValueError(f"Incorrect training budget in {run}")
            logs = read_csv(run / "validation.csv")
            if [int(r["steps"]) for r in logs] != [0, *PROTOCOL["validation_steps"]]:
                raise ValueError(f"Unmatched checkpoint schedule in {run}")
            trajectories[method, seed] = np.array([float(r["coverage_auc"]) for r in logs])
            best = max(logs[1:], key=lambda row: float(row["coverage_auc"]))
            actor_path = run / "best.pt"
            actor = torch.load(actor_path, weights_only=True, map_location="cpu")
            if (actor["steps"], actor["validation_auc"], actor["seed"], actor["variant"]) != (
                    int(best["steps"]), float(best["coverage_auc"]), seed, variant):
                raise ValueError(f"Checkpoint disagrees with best validation record in {run}")
            chosen.append({"method": method, "seed": seed, "steps": actor["steps"],
                           "validation_auc": actor["validation_auc"], "actor": actor_path.as_posix(),
                           "sha256": file_hash(actor_path)})
    freeze_json(ROOT / "checkpoints.json", {"protocol_sha256": file_hash(ROOT / "protocol.json"),
                                             "deployment_sha256": file_hash(ROOT / "deployment_plan.json"),
                                             "actors": chosen})
    learning_summary(trajectories)
    return chosen


def learning_summary(trajectories):
    """Descriptive validation learning speed, using every checkpoint including initialization."""
    steps = np.array([0, *PROTOCOL["validation_steps"]])
    curves, effects = [], []
    integrals = {}
    for method in METHODS:
        scores = np.stack([trajectories[method, s] for s in SEEDS])
        integrals[method] = np.trapezoid(scores, x=steps / steps[-1], axis=1)
        for t, col in zip(steps, scores.T):
            mean, low, high = interval(col)
            curves.append(dict(method=method, steps=t, mean=mean, low=low, high=high))
    for name, weights in CONTRASTS.items():
        paired = sum(weight * integrals[method] for method, weight in weights.items())
        mean, low, high = interval(paired)
        effects.append(dict(contrast=name, metric="budget_averaged_validation_auc",
                            mean=mean, low=low, high=high, seed_wins=int((paired > 0).sum())))
    write_csv(ROOT / "validation_trajectories.csv", curves)
    write_csv(ROOT / "learning_speed.csv", effects)


def episode_arrays(rows, identifiers):
    if [int(row["map"]) for row in rows] != list(range(len(identifiers))):
        raise ValueError("Confirmation map indexes differ")
    if [row["map_hash"] for row in rows] != identifiers:
        raise ValueError("Confirmation terrain hashes differ")
    values = {metric: np.array([float(r[metric]) for r in rows]) for metric in METRICS}
    if any(not np.isfinite(v).all() or (v < 0).any() for v in values.values()):
        raise ValueError("Nonfinite or negative simulation statistic")
    if any((values[k] > 1 + 1e-6).any() for k in FRACTIONS):
        raise ValueError("Invalid fraction")
    if ((values["coverage_auc"] > values["coverage"] + 1e-6).any()
            or (values["coverage"] > values["seen"] + 1e-6).any()
            or (values["steps"] > 512).any()
            or ((values["steps"] < 512) & (values["complete"] == 0)).any()):
        raise ValueError("Invalid coverage or termination metric")
    return values


def confirm():
    actors = seal()
    pool = load_pool(POOL)
    ids = [digest(m) for m in pool]
    if pool.shape != (200, 64, 64) or len(set(ids)) != 200:
        raise ValueError("Confirmation requires 200 unique nominal 64 by 64 maps")
    for source in ("train64", "val64", "size64"):
        if not set(ids).isdisjoint(digest(m) for m in load_pool(Path("data") / f"{source}.npz")):
            raise ValueError(f"Confirmation pool overlaps {source}")
    freeze_json(ROOT / "confirmation.json", {"terrain_sha256": digest(pool), "draw_seed": DRAW_SEED,
                                              "checkpoints_sha256": file_hash(ROOT / "checkpoints.json")})
    results = {}
    seed_rows = []
    for row in actors:
        method, seed = row["method"], row["seed"]
        path = ROOT / "episodes" / method / f"{seed}.csv"
        if not path.is_file():
            episodes = evaluate(POOL, row["actor"], horizon=512, seed=DRAW_SEED, audit=True)
            episode_arrays(episodes, ids)
            write_csv(path, episodes)
        values = episode_arrays(read_csv(path), ids)
        results[method, seed] = values
        seed_rows.append(dict(method=method, seed=seed, **{k: v.mean() for k, v in values.items()}))
        print("evaluated", method, seed, flush=True)
    write_csv(ROOT / "seed_means.csv", seed_rows)
    summarize(results)


def summarize(results):
    summaries, contrasts, checks = [], [], []
    for metric in METRICS:
        by_method = {m: np.stack([results[m, s][metric] for s in SEEDS]) for m in METHODS}
        for method, values in by_method.items():
            mean, low, high = interval(values.mean(1))
            summaries.append(dict(method=method, metric=metric, mean=mean, low=low, high=high))
        for name, weights in CONTRASTS.items():
            paired = sum(w * by_method[m] for m, w in weights.items())
            by_seed = paired.mean(1)
            mean, low, high = interval(by_seed)
            contrasts.append(dict(contrast=name, metric=metric, mean=mean, low=low, high=high,
                                  seed_wins=int((by_seed > 0).sum())))
            if metric == "coverage_auc":
                check = sensitivity("large", paired)
                check["contrast"] = name
                checks.append(check)
    write_csv(ROOT / "means.csv", summaries)
    write_csv(ROOT / "contrasts.csv", contrasts)
    write_csv(ROOT / "sensitivity.csv", checks)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "train", "seal", "confirm"])
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    freeze_json(ROOT / "protocol.json", PROTOCOL)
    freeze_json(ROOT / "deployment_plan.json", DEPLOYMENT)
    if args.action == "train":
        train_all(args.workers)
    elif args.action == "seal":
        seal()
    elif args.action == "confirm":
        confirm()


if __name__ == "__main__":
    main()
