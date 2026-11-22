"""Recompute navigation effects from paired mission records and audit the held-out release."""
import argparse
import json
from pathlib import Path

import numpy as np

from .decision_experiment import GUIDED, HORIZONS, PRIMITIVE, ROOT, file_sha, read_csv
from .decision_maps import DRAWS, MAPS, audit
from .evaluate import write_csv
from .extension_analysis import estimate
from .maps import digest, load_pool

METRICS = ("complete", "steps", "coverage_auc", "coverage", "seen", "relay_cells", "sends",
           "useful_send_fraction", "failed_forward", "attempted_forward", "poi_time")
LEARNED = ("trained", "reset", "compressed", "trained_move", "trained_send")
HAND = ("static", "mixer", "adaptive")
SHORT = ("static_q", "short_static", "short_mixer", "short_adaptive")


def outcomes(task, method, seeds, ids, hashes):
    records = []
    for seed in seeds:
        repeats = []
        for draw in DRAWS:
            f = ROOT / "episodes" / task / method / str(seed) / f"{draw}.csv"
            rows = read_csv(f)
            hashes[f.relative_to(ROOT).as_posix()] = file_sha(f)
            if [(r["map_hash"], int(r["map"]), int(r["draw"])) for r in rows] != list(zip(ids, range(len(ids)), [draw]*len(ids))):
                raise ValueError(f"Misaligned held-out maps or draws in {f}")
            y = np.array([[float(r[k]) for k in METRICS] for r in rows])
            complete, steps, area, coverage = y[:, :4].T
            if not (np.isfinite(y).all() and np.isin(complete, [0, 1]).all()
                    and np.all((area >= 0) & (area <= coverage + 1.e-8)) and np.all(coverage <= 1)
                    and np.all((coverage == 1) == (complete == 1))
                    and np.all(steps[complete == 0] == HORIZONS[task])):
                raise ValueError(f"Invalid or censored endpoint in {f}")
            repeats.append(y)
        records.append(np.stack(repeats))
    return np.stack(records)  # training seed, action repeat, map, endpoint


def derive():
    maps = load_pool(MAPS)
    ids = audit(maps)
    manifest = json.loads((MAPS.parent / "manifest.json").read_text())
    if ids != manifest["map_ids"] or digest(maps) != manifest["sha256"]:
        raise ValueError("Confirmation terrain differs from the precommitted split")
    seal = json.loads((ROOT / "navigation_seal.json").read_text())
    for filename, expected in seal["sources"].items():
        if file_sha(filename) != expected:
            raise ValueError(f"Changed sealed input {filename}")
    training = json.loads((ROOT / "training_seal.json").read_text())
    if [record["seed"] for record in training["runs"]] != list(GUIDED):
        raise ValueError("Unexpected guided training roster")
    for record in training["runs"]:
        folder = ROOT / "runs" / str(record["seed"])
        for name in ("initial", "best", "last"):
            if file_sha(folder / f"{name}.pt") != record["file_sha256"][name]:
                raise ValueError(f"Changed {name} checkpoint at {folder}")
    summary, comparisons, seeds, draws, digests = [], [], [], [], {}
    for task, training in (("primitive", PRIMITIVE), ("guided", GUIDED)):
        methods = LEARNED + HAND + (SHORT if task == "primitive" else ())
        per = {}
        for method in methods:
            samples = outcomes(task, method, training if method in LEARNED else [0], ids, digests)
            per[method] = samples.mean(axis=1)
            for j, metric in enumerate(METRICS):
                a = per[method][:, :, j]
                summary.append({"task": task, "method": method, "metric": metric, **estimate(a)})
                for index, draw in enumerate(DRAWS):
                    draws.append({"task": task, "method": method, "metric": metric, "draw": draw,
                                  "mean": samples[:, index, :, j].mean()})
        contrasts = {f"trained_minus_{m}": per["trained"] - per[m] for m in methods if m != "trained"}
        contrasts["trained_minus_validation_winner"] = per["trained"] - per[seal["validation_winner"][task]]
        contrasts["move_given_compressed_send"] = per["trained_move"] - per["compressed"]
        contrasts["send_given_compressed_move"] = per["trained_send"] - per["compressed"]
        contrasts["move_given_trained_send"] = per["trained"] - per["trained_send"]
        contrasts["send_given_trained_move"] = per["trained"] - per["trained_move"]
        contrasts["move_send_interaction"] = per["trained"] - per["trained_move"] - per["trained_send"] + per["compressed"]
        for name, delta in contrasts.items():
            for j, metric in enumerate(METRICS):
                a = delta[:, :, j]
                comparisons.append({"task": task, "contrast": name, "metric": metric, **estimate(a)})
                if metric in ("complete", "steps", "coverage_auc", "coverage"):
                    for seed, mean in zip(training, a.mean(axis=1)):
                        seeds.append({"task": task, "contrast": name, "metric": metric, "seed": seed, "mean": mean})
    return (summary, comparisons, seeds, draws), digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    tables, hashes = derive()
    names = ("summary.csv", "contrasts.csv", "seed_effects.csv", "draw_effects.csv")
    for fn, data in zip(names, tables):
        path = ROOT / fn
        if args.write:
            write_csv(path, data)
        else:
            observed = read_csv(path)
            if len(data) != len(observed):
                raise ValueError(f"Table length changed: {path}")
            for row, old in zip(data, observed):
                for k, value in row.items():
                    if isinstance(value, (float, int, np.number)):
                        if not np.isclose(float(old[k]), value, rtol=1.e-9, atol=1.e-9):
                            raise ValueError(f"Result changed: {path}, {k}")
                    elif old[k] != value:
                        raise ValueError(f"Identity changed: {path}, {k}")
    index = {"unique_maps": len(load_pool(MAPS)), "action_repeats": list(DRAWS), "models": {
                "guided": list(GUIDED), "primitive": list(PRIMITIVE)}, "raw_episodes": len(hashes)*256,
             "navigation_seal": file_sha(ROOT / "navigation_seal.json"), "raw_sha256": hashes}
    audit_path = ROOT / "verified.json"
    if args.write:
        audit_path.write_text(json.dumps(index, indent=2) + "\n")
    elif index != json.loads(audit_path.read_text()):
        raise ValueError("Navigation verification index changed")
    print(f"{len(hashes)} paired episode files, {index['raw_episodes']:,} rollouts verified.")


if __name__ == "__main__":
    main()
