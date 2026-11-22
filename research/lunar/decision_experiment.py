"""Paired closed-loop tests of learned rover decisions and matched action-frequency controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .decision_maps import DRAWS, MAPS
from .env import BatchEnv, OBS_DIM
from .evaluate import uniforms_for, write_csv
from .hybrid import GuidedEnv
from .learn import load_policy as primitive_policy, new_policy
from .maps import digest, load_pool

ROOT = Path("results/decision")
PRIMITIVE = tuple(range(101, 1011, 101))
GUIDED = (137, 263, 389, 521, 653, 787, 919, 1051)
HORIZONS = {"guided": 2048, "primitive": 512}
QD = (4, 16, 32, 64, 128, 256, 512, 1024)
CALIBRATION = 519771
BASELINE_DRAW = 61513
TRAINING_POOL = Path("data/train64.npz")
VALIDATION_POOL = Path("data/val64.npz")


def file_sha(path):
    payload = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".md", ".json", ".csv"):
        payload = payload.replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def checkpoint(task, seed):
    if task == "guided":
        return ROOT / "runs" / str(seed) / "best.pt"
    return Path("results/extension/replication/runs/full") / str(seed) / "best.pt"


def actor(task, seed, trained=True):
    if task == "guided":
        from .decision_train import load_policy
        return load_policy(seed, trained=trained)
    if trained:
        return primitive_policy(checkpoint(task, seed))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return new_policy(OBS_DIM, 64, "full")


def environment(task, size):
    if task == "guided":
        return GuidedEnv(size, q=32, horizon=HORIZONS[task])
    return BatchEnv(size, horizon=HORIZONS[task])


def condition(task, local, mask):
    phase = np.minimum(7, (8 * local[..., 72]).astype(int))
    if task == "guided":
        a, b, c = np.moveaxis(local[..., OBS_DIM:].reshape(*mask.shape[:-1], 3, 4).argmax(-1), -1, 0)
        group = ((a * 4 + b) * 4 + c) * 2 + mask[..., 3]
    else:
        group = (4 * (local[..., 81] > .5) + 2 * mask[..., 3] + (local[..., 93] > .5))
    return group, phase


def pick(probability, uniforms):
    total = probability.sum(axis=-1, keepdims=True)
    if not (total > 0).all():
        raise ValueError("Action distribution has empty support")
    cdf = np.cumsum(probability / total, axis=-1)
    cdf[..., -1] = 1.
    return (uniforms[..., None] >= cdf).sum(axis=-1).astype(np.int32)


@torch.inference_mode()
def probabilities(policy, local, mask):
    logits = policy.scores(torch.from_numpy(local), torch.from_numpy(mask))
    return logits.softmax(-1).numpy().astype(np.float64)


class Tables:
    def __init__(self, task, sums, counts):
        self.task = task
        self.sums = sums
        self.counts = counts
        self.pooled = sums.sum(axis=1)

    def probabilities(self, local, mask):
        group, phase = condition(self.task, local, mask)
        weights = self.sums[group, phase]
        weights = np.where((self.counts[group, phase] > 0)[..., None], weights, self.pooled[group])
        weights = np.where((weights.sum(-1) > 0)[..., None], weights, mask.astype(float))
        weights = weights * mask
        return weights / weights.sum(axis=-1, keepdims=True)


def compose(send_source, move_source):
    """Keep broadcast chance and relative motor-action preferences independently."""
    send = send_source[..., 3:4]
    motors = move_source[..., :3]
    total = motors.sum(axis=-1, keepdims=True)
    relative = np.divide(motors, total, out=np.zeros_like(motors), where=total > 0)
    if np.any((total <= 0) & (send < 1 - 1.e-6)):
        raise ValueError("Different motor-action support between controllers")
    return np.concatenate((relative * (1. - send), send), axis=-1)


def table_path(task, seed):
    return ROOT / "distilled" / task / f"{seed}.npz"


def calibrate(task, seed):
    torch.set_num_threads(1)
    tables = table_path(task, seed)
    model = actor(task, seed)
    maps = load_pool(TRAINING_POOL)[:128]
    groups = 128 if task == "guided" else 8
    counts = np.zeros((groups, 8), dtype=np.int64)
    sums = np.zeros((groups, 8, 4), dtype=np.float64)
    for start in range(0, len(maps), 64):
        chunk = maps[start:start + 64]
        draws = uniforms_for(CALIBRATION, range(start, start + len(chunk)), HORIZONS[task], 3)
        with environment(task, len(chunk)) as env:
            env.reset(chunk)
            live = np.ones(len(chunk), bool)
            for u in draws:
                local, mask = env.local()
                p = probabilities(model, local, mask)
                group, phase = condition(task, local, mask)
                codes = (group[live] * 8 + phase[live]).ravel()
                counts += np.bincount(codes, minlength=groups*8).reshape(groups, 8)
                probs = p[live].reshape(-1, 4)
                for a in range(4):
                    sums[:, :, a] += np.bincount(codes, weights=probs[:, a],
                                                  minlength=groups*8).reshape(groups, 8)
                _, done = env.step(pick(p, u))
                live = ~done
                if not live.any():
                    break
    np.testing.assert_allclose(sums.sum(axis=-1), counts, rtol=1.e-6)
    tables.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tables, counts=counts, sums=sums)
    json_write(tables.with_suffix(".json"), {"policy": file_sha(checkpoint(task, seed)),
               "training_map_sha": digest(maps), "draw_seed": CALIBRATION,
               "contributing_decisions": int(counts.sum()), "table_sha": file_sha(tables)})
    if task == "primitive":
        initial = actor(task, seed, trained=False)
        val = load_pool(VALIDATION_POOL)
        result = simulate(task, "reset", seed, 1729, val, override=initial)
        observed = np.mean([r["coverage_auc"] for r in result])
        original = float(read_csv(checkpoint(task, seed).parent / "validation.csv")[0]["coverage_auc"])
        if abs(observed - original) > 1.e-8:
            raise ValueError(f"Step-zero validation replay for {seed}: {observed} vs {original}")
    print("calibrated", task, seed, int(counts.sum()), flush=True)


def simulate(task, method, seed, draw, maps, *, override=None, spec=None):
    torch.set_num_threads(1)
    model = override
    table = None
    threshold = spec.get("q") if method == "static_q" else None
    if method in ("compressed", "trained_send", "trained_move"):
        with np.load(table_path(task, seed)) as data:
            table = Tables(task, data["sums"], data["counts"])
        if method != "compressed":
            model = actor(task, seed)
    elif method in ("trained", "reset") and model is None:
        model = actor(task, seed, trained=method == "trained")
    outcomes = []
    for first in range(0, len(maps), 64):
        chunk = maps[first:first+64]
        ids = range(first, first + len(chunk))
        is_hand = method.removeprefix("short_") in ("static", "mixer", "adaptive")
        if is_hand:
            env = GuidedEnv(len(chunk), q=32, horizon=HORIZONS[task])
        else:
            env = environment(task, len(chunk))
        with env:
            env.reset(chunk)
            if method == "static_q":
                metrics = env.run_heuristic(threshold)
            else:
                if is_hand:
                    from .decision_baselines import BaselineController
                    hand = BaselineController(env, spec)
                for u in uniforms_for(draw, ids, HORIZONS[task], 3):
                    if is_hand:
                        actions = hand.actions(u)
                    else:
                        local, mask = env.local()
                        if table is None:
                            actions = model.act(local, mask, uniforms=u)
                        else:
                            p = table.probabilities(local, mask)
                            if method != "compressed":
                                learned = probabilities(model, local, mask)
                                p = compose(learned, p) if method == "trained_send" else compose(p, learned)
                            actions = pick(p, u)
                    _, done = env.step(actions)
                    if done.all():
                        break
                metrics = env.metrics()
            for i, mid in enumerate(ids):
                outcomes.append({"map": mid, "map_hash": digest(chunk[i]), "draw": draw,
                                 **{k: float(v[i]) for k, v in metrics.items()}})
    return outcomes


def static_validation():
    maps = load_pool(VALIDATION_POOL)
    stats = []
    for q in QD:
        result = simulate("primitive", "static_q", 0, BASELINE_DRAW, maps, spec={"q": q})
        write_csv(ROOT / "short_frontier" / f"{q}.csv", result)
        stats.append({"q": q, "area": np.mean([r["coverage_auc"] for r in result])})
    best = max(stats, key=lambda r: r["area"])
    json_write(ROOT / "short_frontier" / "choice.json", {"candidates": stats, "best": best["q"]})


def seal():
    from .decision_baselines import load_selected
    chosen = load_selected()
    short = load_selected(ROOT / "baselines_short")
    if any(name not in chosen for name in ("static", "mixer", "adaptive")):
        raise ValueError("Missing hand controller families")
    bound = [Path("DECISION_PROTOCOL.md"), Path("lunar/decision_experiment.py"),
             Path("lunar/decision_baselines.py"), Path("lunar/decision_train.py"),
             Path("data/decision/manifest.json"), ROOT / "training_seal.json",
             ROOT / "short_frontier/choice.json", ROOT / "baselines/selected.json",
             ROOT / "baselines_short/selected.json"]
    for task, seeds in (("guided", GUIDED), ("primitive", PRIMITIVE)):
        for seed in seeds:
            bound += [checkpoint(task, seed), table_path(task, seed), table_path(task, seed).with_suffix(".json")]
            if task == "guided":
                bound.append(checkpoint(task, seed).parent / "initial.pt")
    hand = {**chosen, **{"short_" + name: spec for name, spec in short.items()}}
    champions = {}
    for task, directory in (("guided", "baselines"), ("primitive", "baselines_short")):
        winner = json.loads((ROOT / directory / "selected.json").read_text())["cross_family_winner"]
        champions[task] = winner if task == "guided" else "short_" + winner
    seal = {"sources": {p.as_posix(): file_sha(p) for p in bound}, "hand": hand, "validation_winner": champions,
            "short_q": json.loads((ROOT / "short_frontier/choice.json").read_text())["best"]}
    path = ROOT / "navigation_seal.json"
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError("Sealed policies or protocol have changed")
    json_write(path, seal)


def job(arg):
    task, method, seed, draw = arg
    path = ROOT / "episodes" / task / method / str(seed) / f"{draw}.csv"
    if path.exists():
        return
    settings = json.loads((ROOT / "navigation_seal.json").read_text())
    spec = {"q": settings["short_q"]} if method == "static_q" else settings["hand"].get(method)
    result = simulate(task, method, seed, draw, load_pool(MAPS), spec=spec)
    write_csv(path, result)
    print("evaluated", *arg, flush=True)


def work(arg):
    return calibrate(*arg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("calibrate", "short-frontier", "seal", "confirm"))
    p.add_argument("--task", choices=("primitive", "guided", "both"), default="both")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    tasks = HORIZONS if args.task == "both" else [args.task]
    if args.action == "short-frontier":
        return static_validation()
    if args.action == "seal":
        return seal()
    taskseeds = {"guided": GUIDED, "primitive": PRIMITIVE}
    if args.action == "calibrate":
        jobs = [(t, s) for t in tasks for s in taskseeds[t]]
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(work, jobs))
    else:
        seal()
        jobs = [(t, m, s, d) for t in tasks for m in ("trained", "reset", "compressed", "trained_send", "trained_move")
                for s in taskseeds[t] for d in DRAWS]
        jobs.extend((t, m, 0, d) for t in tasks for m in ("static", "mixer", "adaptive") for d in DRAWS)
        if "primitive" in tasks:
            jobs.extend(("primitive", m, 0, d) for m in ("static_q", "short_static", "short_mixer", "short_adaptive") for d in DRAWS)
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(job, jobs))


if __name__ == "__main__":
    main()
