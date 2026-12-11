"""Fit a bounded threshold adjustment to the frozen one-bit handwritten scheduler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from .maps import digest, load_pool
from . import slot_hand as hand

ROOT = Path("results/slot/residual")
TRAIN = Path("data/train64.npz")
VALID = Path("data/val64.npz")
TRAIN_NAVS = (101, 303, 505)
VAL_NAVS = (101, 303, 505, 707, 909)
FITS = (17, 41, 73)
ROUNDS = 6
DIRECTIONS = 8
TRAIN_MAPS = 12
CHECKPOINTS = (2, 4, 6)
OUTCOMES = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois")
DIM = 15
IDENTITY = (0.,) * DIM


@lru_cache(maxsize=1)
def anchor():
    spec = hand.load_selected()["joint"]
    if spec["id"] != "h252":
        raise ValueError("This residual requires the registered h252 baseline")
    return hand.HandPolicy(spec)


class Residual:
    """Adjust local cut points by at most 1.8× in either direction."""
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=np.float64)
        if self.weights.ndim not in (1, 2) or self.weights.shape[-1] != DIM:
            raise ValueError("Residual requires fifteen weights per policy")
        if not np.isfinite(self.weights).all():
            raise ValueError("Non-finite residual weights")
        self.hand = anchor()

    def _adjust(self, private, role):
        n = len(private)
        w = np.broadcast_to(self.weights, (n, DIM))
        ix = np.arange(n)
        targets, pois, direct, peer, contact, age, elapsed, known = private.T
        composition = (17.*pois - targets) / (64. + 17.*pois + targets)
        outstanding = np.clip(targets / (64. + 4096.*known), 0., 1.)
        shared = np.stack((composition, 2.*contact-1., 2.*np.minimum(age/40., 1.)-1.,
                           2.*known-1., 2.*outstanding-1., 2.*peer-1.), axis=-1)
        local = (w[ix, role] + (2.*elapsed-1.)*w[ix, 3+role]
                 + (2.*direct-1.)*w[ix, 6+role] + np.sum(w[:, 9:]*shared, axis=1))
        return np.exp(np.log(1.8) * np.tanh(local))

    def encode(self, context, private):
        cut = self.hand._cut(context) * self._adjust(private, 0)
        return (self.hand._score(private) >= cut).astype(np.uint8)

    def grant(self, context, private, bit):
        role = np.asarray(bit, dtype=np.intp) + 1
        spec = self.hand.spec
        cut = self.hand._cut(context) * np.where(bit, spec["high"], spec["low"])
        return self.hand._score(private) < cut * self._adjust(private, role)


@lru_cache(maxsize=2)
def pool(path):
    return load_pool(path)


def _run(args):
    from .slot_mission import evaluate
    path, nav, draw, ids, labels, vectors = args
    m = len(ids)
    grid = np.tile(pool(path)[ids], (len(labels), 1, 1))
    policy = Residual(np.repeat(vectors, m, axis=0))
    rows = evaluate(grid, policy, navigator_seed=nav, draw=draw, map_ids=np.tile(ids, len(labels)),
                    horizon=512, period=8, batch=len(grid))
    return [dict(candidate=labels[i//m], navigator=nav, draw=draw, map=row["map"],
                 map_hash=row["map_hash"], **{k: row[k] for k in OUTCOMES})
            for i, row in enumerate(rows)]


def episodes(executor, path, navs, draw, ids, candidates):
    batch = max(1, 96 // len(ids))
    jobs = []
    for nav in navs:
        for start in range(0, len(candidates), batch):
            block = candidates[start:start+batch]
            jobs.append((path, nav, draw, np.asarray(ids), [c[0] for c in block],
                         np.array([c[1] for c in block])))
    return [r for group in executor.map(_run, jobs) for r in group]


def scores(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault(r["candidate"], []).append(r)
    return {c: {k: float(np.mean([a[k] for a in sample])) for k in OUTCOMES}
            for c, sample in grouped.items()}


def training_round(executor, seed, gen, center, rng):
    # Matched perturbations share maps and motor draws across both signs, the
    # center, and the exact handwritten policy. The next round samples fresh maps.
    ids = rng.choice(len(pool(TRAIN)), size=TRAIN_MAPS, replace=False)
    draw = int(rng.integers(1_000_000, 2_000_000))
    directions = rng.normal(size=(DIRECTIONS, DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radius = 1.3 - .12*(gen-1)
    step = .5 - .045*(gen-1)
    candidates = [("identity", IDENTITY), ("center", center)]
    for i, d in enumerate(directions):
        candidates.extend(((f"plus{i}", center+radius*d), (f"minus{i}", center-radius*d)))
    rows = episodes(executor, TRAIN, TRAIN_NAVS, draw, ids, candidates)
    fit = scores(rows)
    advantages = np.array([fit[f"plus{i}"]["objective"] - fit[f"minus{i}"]["objective"]
                           for i in range(DIRECTIONS)])
    gradient = advantages @ directions
    magnitude = float(np.linalg.norm(gradient))
    next_center = center if magnitude == 0 else np.clip(center + step*gradient/magnitude, -1., 1.)
    trajectory = dict(seed=seed, generation=gen, draw=draw, train_map_ids=ids.tolist(),
                      radius=radius, step=step, after=next_center.tolist(),
                      paired_advantages=advantages.tolist(),
                      candidates=[dict(candidate=c, weights=list(v), **fit[c]) for c,v in candidates])
    for r in rows:
        r.update(fit=seed, generation=gen)
    return next_center, trajectory, rows


def validation_summary(rows):
    summary = scores(rows)
    identity = {(r["navigator"], r["map"]): r for r in rows if r["candidate"] == "identity"}
    if set(identity) != {(s, m) for s in VAL_NAVS for m in range(48)}:
        raise ValueError("Incomplete validation pairing")
    paired = []
    for name in summary:
        for nav in VAL_NAVS:
            group = [r for r in rows if r["candidate"] == name and r["navigator"] == nav]
            if len(group) != 48 or sorted(r["map"] for r in group) != list(range(48)):
                raise ValueError("Missing validation terrains")
            for r in group:
                base = identity[nav, r["map"]]
                if (r["draw"], r["map_hash"]) != (base["draw"], base["map_hash"]):
                    raise ValueError("Validation pairs differ")
            diff = np.array([[r[k] - identity[nav, r["map"]][k] for k in OUTCOMES] for r in group])
            paired.append(dict(candidate=name, navigator=nav, maps=len(group),
                               **{k:float(np.mean(diff[:,i])) for i,k in enumerate(OUTCOMES)},
                               joint_wins=int((diff[:,0]>0).sum()), joint_losses=int((diff[:,0]<0).sum())))
    return summary, paired


def policy_ranking(summary, candidates):
    weight = {name: np.linalg.norm(w) for name,w in candidates}
    return sorted(summary, key=lambda c: (-summary[c]["objective"], weight[c], c))


def tune(workers):
    if workers not in range(1, 5):
        raise ValueError("Allowed worker count is one to four")
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/"selected.sha256").exists():
        raise FileExistsError("The registered residual is sealed")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    # Write the fitting/selection contract before rollouts.
    protocol = dict(train_pool=TRAIN.as_posix(), train_digest=digest(pool(TRAIN)),
                    val_pool=VALID.as_posix(), val_digest=digest(pool(VALID)), base="h252",
                    hand_seal=(hand.ROOT/"selected.sha256").read_text().strip(),
                    fits=FITS, fit_navigators=TRAIN_NAVS, validation_navigators=VAL_NAVS,
                    train_maps_per_update=TRAIN_MAPS, paired_directions=DIRECTIONS, updates=ROUNDS,
                    validation_checkpoints=CHECKPOINTS, validation_draw=hand.DRAW,
                    validation_ranking="Mean joint endpoint descending, L2 residual norm ascending, candidate name",
                    maximum_threshold_factor=1.8, private_features=8, full_episode_horizon=512, period=8)
    hand._write(ROOT/"protocol.json", protocol)
    candidates = [("identity", IDENTITY)]
    trajectories, training = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=hand._worker_setup) as executor:
        for seed in FITS:
            center = np.zeros(DIM)
            rng = np.random.default_rng(seed)
            for gen in range(1, ROUNDS+1):
                center, record, rows = training_round(executor, seed, gen, center, rng)
                trajectories.append(record)
                training.extend(rows)
                if gen in CHECKPOINTS:
                    candidates.append((f"fit{seed}_step{gen}", center.copy()))
            print(f"Completed training fit {seed}", flush=True)
        hand._write(ROOT/"training.json", trajectories)
        hand._csv(ROOT/"train_episodes.csv", training)
        valid = episodes(executor, VALID, VAL_NAVS, hand.DRAW, list(range(48)), candidates)
    val, paired = validation_summary(valid)
    ranking = policy_ranking(val, candidates)
    hand._csv(ROOT/"validation_episodes.csv", valid)
    hand._csv(ROOT/"validation_paired.csv", paired)
    hand._csv(ROOT/"validation_scores.csv", [dict(candidate=c, **val[c]) for c in ranking])
    files = ("protocol.json", "training.json", "train_episodes.csv", "validation_episodes.csv",
             "validation_paired.csv", "validation_scores.csv")
    winner = ranking[0]
    hand._write(ROOT/"selected.json",
                dict(candidate=winner, weights=list(dict(candidates)[winner]), validation=val[winner],
                     identity_validation=val["identity"], fit_episodes=len(training),
                     validation_episodes=len(valid), source_sha256=hand._hash(Path(__file__)),
                     files={p:hand._hash(ROOT/p) for p in files}))
    (ROOT/"selected.sha256").write_bytes((hand._hash(ROOT/"selected.json")+"\n").encode())
    print(winner, val[winner], flush=True)


def load_policy():
    path = ROOT/"selected.json"
    if hand._hash(path) != (ROOT/"selected.sha256").read_text().strip():
        raise ValueError("Residual selection seal differs")
    record = json.loads(path.read_text())
    if record["source_sha256"] != hand._hash(Path(__file__)):
        raise ValueError("Residual source differs from the selected policy")
    return Residual(record["weights"])


def verify():
    load_policy()
    record = json.loads((ROOT/"selected.json").read_text())
    for path, expected in record["files"].items():
        if hand._hash(ROOT/path) != expected:
            raise ValueError(f"Residual evidence differs in {path}")
    protocol = json.loads((ROOT/"protocol.json").read_text())
    if (protocol["hand_seal"] != (hand.ROOT/"selected.sha256").read_text().strip()
            or protocol["train_digest"] != digest(pool(TRAIN)) or protocol["val_digest"] != digest(pool(VALID))):
        raise ValueError("Residual anchor or terrain differs")
    with (ROOT/"validation_episodes.csv").open(newline="") as f:
        rows = [dict(candidate=r["candidate"], navigator=int(r["navigator"]), map=int(r["map"]),
                     map_hash=r["map_hash"], draw=int(r["draw"]), **{k:float(r[k]) for k in OUTCOMES})
                for r in csv.DictReader(f)]
    traces = json.loads((ROOT/"training.json").read_text())
    weights = dict(identity=IDENTITY)
    for t in traces:
        if t["generation"] in CHECKPOINTS:
            weights[f"fit{t['seed']}_step{t['generation']}"] = t["after"]
    val, _ = validation_summary(rows)
    winner = policy_ranking(val, weights.items())[0]
    if (winner != record["candidate"] or list(weights[winner]) != record["weights"]
            or val[winner] != record["validation"] or val["identity"] != record["identity_validation"]):
        raise ValueError("Residual validation rank differs")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tune", "verify"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "tune":
        tune(args.workers)
    else:
        print(verify())
