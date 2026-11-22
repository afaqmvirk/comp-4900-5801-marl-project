"""Reproduce the guided MAPPO training matrix, fresh-map comparisons and paired estimates."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .analyze import interval
from .env import METRICS
from .evaluate import evaluate as physical_evaluate, write_csv
from .extension_analysis import estimate
from .hybrid import ROOT, SCALES, SEEDS, evaluate, load
from .maps import load_pool

POOLS = {"base": Path("data/extension/confirm16.npz"), "large": Path("data/extension/confirm64.npz")}
ARCHIVED = Path("results/extension/handoff/confirm")


def completed(scale, seed):
    out = ROOT / "runs" / scale / str(seed)
    if not (out / "complete.json").is_file():
        return False
    meta = json.loads((out / "complete.json").read_text())
    return meta["seed"] == seed and meta["joint_steps"] == 1048576 and (out / "best.pt").is_file()


def train_one(job):
    scale, seed = job
    if completed(scale, seed):
        return
    options = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}
    cmd = [sys.executable, "-m", "lunar.hybrid", "train", "--scale", scale, "--seed", str(seed)]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(cmd, check=True, env=environment, **options)


def static_selection():
    """Compare each single proposal on validation before opening the confirmation pools."""
    rows, selected = [], {}
    for scale, (_, val, horizon, nominal) in SCALES.items():
        candidates = []
        for q in (4, nominal, 128):
            data = physical_evaluate(Path("data") / f"{val}.npz", controller="frontier",
                                     q=q, horizon=horizon, audit=True)
            record = dict(scale=scale, q=q, **{k: np.mean([r[k] for r in data]) for k in METRICS})
            candidates.append(record)
            rows.append(record)
        selected[scale] = max(candidates, key=lambda row:(row["coverage_auc"],-row["q"]))["q"]
    for row in rows:
        row["selected_by_area"] = int(row["q"] == selected[row["scale"]])
    write_csv(ROOT / "static_validation.csv", rows)
    return selected


def confirm():
    # Validate that all candidates are fixed before opening either confirmation suite.
    if not all(completed(s, i) for s in SCALES for i in SEEDS):
        raise ValueError("Complete the ten predefined training runs before confirmation")
    torch.set_num_threads(1)
    static_selection()
    selections = []
    for scale, path in POOLS.items():
        maps = load_pool(path)
        _, _, horizon, q = SCALES[scale]
        for method in ("learned", "uniform", "prior"):
            for seed in SEEDS if method == "learned" else (0,):
                run = ROOT / "runs" / scale / str(seed)
                actor = None
                if method == "learned":
                    best = run / "best.pt"
                    actor, model = load(best)
                    with (run / "validation.csv").open(newline="") as f:
                        curve = [r for r in csv.DictReader(f) if int(r["steps"]) > 0]
                    winner = max(curve, key=lambda row: float(row["coverage_auc"]))
                    if (int(winner["steps"]) != model["steps"] or model["seed"] != seed or
                            float(winner["coverage_auc"]) != model["validation_auc"] or model["q"] != q):
                        raise ValueError(f"Checkpoint disagrees with the validation selection at {run}")
                    selections.append(dict(scale=scale, seed=seed, steps=model["steps"],
                                           validation_auc=model["validation_auc"],
                                           best_sha256=hashlib.sha256(best.read_bytes()).hexdigest()))
                rows = evaluate(maps, horizon=horizon, q=q, controller=method, policy=actor, seed=993017)
                write_csv(ROOT / "confirm" / scale / method / f"{seed}.csv", rows)
        for name, threshold in (("frontier_low", 4), ("frontier_high", 128)):
            rows = physical_evaluate(path, controller="frontier", q=threshold, horizon=horizon,
                                     seed=993017, audit=True)
            write_csv(ROOT / "confirm" / scale / name / "0.csv", rows)
    write_csv(ROOT / "checkpoints.csv", selections)


def read_metrics(path, hashes, fields=METRICS):
    with path.open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["map"]))
    if [(int(r["map"]),r["map_hash"]) for r in rows] != list(enumerate(hashes)):
        raise ValueError(f"Map identities differ in {path}")
    return {key: np.array([float(r[key]) for r in rows]) for key in fields}


def analyze():
    summary, effects, behavior = [], [], []
    with (ROOT / "static_validation.csv").open(newline="") as f:
        best_q = {r["scale"]:int(r["q"]) for r in csv.DictReader(f) if r["selected_by_area"] == "1"}
    for scale, pool in POOLS.items():
        hashes = [hashlib.sha256(m).hexdigest() for m in load_pool(pool)]
        groups = {}
        for method in ("learned", "uniform", "prior", "full", "frontier", "frontier_low", "frontier_high"):
            learned = method in ("learned", "full")
            ids = SEEDS if learned else ((11,) if method == "frontier" else (0,))
            base = ARCHIVED if method in ("full", "frontier") else ROOT / "confirm"
            fields = METRICS
            if method in ("learned", "prior", "uniform"):
                fields += ("rover_decisions", "multiple_choices", "nominal_overrides")
            raws = [read_metrics(base / scale / method / f"{i}.csv", hashes, fields) for i in ids]
            if "rover_decisions" in fields:
                for seed, raw in zip(ids, raws):
                    actions = raw["rover_decisions"].sum()
                    choices = raw["multiple_choices"].sum()
                    overrides = raw["nominal_overrides"].sum()
                    if choices < overrides or actions < choices or not actions:
                        raise ValueError("Invalid policy decision counts")
                    behavior.append(dict(scale=scale, method=method, seed=seed, decisions=int(actions),
                                         choice_fraction=choices/actions, override_fraction=overrides/actions,
                                         override_given_choice=overrides/choices if choices else 0,
                                         broadcast_fraction=raw["sends"].sum()/actions))
            groups[method] = {key: np.stack([r[key] for r in raws]) for key in METRICS}
            for key, data in groups[method].items():
                if learned:
                    mean, low, high = interval(data.mean(axis=1))
                else:
                    mean, low, high = interval(data[0], unit="map")
                summary.append(dict(scale=scale, method=method, metric=key, mean=mean, low=low,
                                    high=high, resampling_unit="seed" if learned else "map"))
        best = {4: "frontier_low", SCALES[scale][3]: "frontier", 128: "frontier_high"}[best_q[scale]]
        groups["best_static"] = groups[best]
        for method in ("uniform", "prior", "frontier", "full", "frontier_low", "frontier_high", "best_static"):
            for key in METRICS:
                d = groups["learned"][key] - groups[method][key]
                by_seed = d.mean(axis=1)
                mean, low, high = interval(by_seed)
                sensitivity = estimate(d)
                effects.append(dict(scale=scale, comparator=method, metric=key, mean=mean, low=low,
                                    high=high, n_map=len(hashes), n_seed=len(by_seed),
                                    positive_seeds=int((by_seed > 0).sum()),
                                    cross_low=sensitivity["cross_low"], cross_high=sensitivity["cross_high"],
                                    sign_flip_p=sensitivity["sign_flip_p"]))
    write_csv(ROOT / "summary.csv", summary)
    write_csv(ROOT / "paired_effects.csv", effects)
    write_csv(ROOT / "behavior.csv", behavior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "static-validation", "confirm", "analyze"))
    p.add_argument("--workers", choices=[1,2], type=int, default=2)
    a = p.parse_args()
    if a.action == "train":
        jobs = [(scale,seed) for seed in SEEDS for scale in ("large","base")]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(train_one, jobs))
    elif a.action == "confirm":
        confirm()
    elif a.action == "static-validation":
        static_selection()
    else:
        analyze()


if __name__ == "__main__":
    main()
