"""Switch between two frozen navigation proposals using each rover's private obstacle count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import weakref

import numpy as np

from . import ship_dense_hand as dense
from . import slot_hand


OUT = Path("results/ship/field_hybrid")
TICKS = (24, 40, 64, 96)
CUTOFFS = (.18, .20, .21, .22, .24)
CONTROLS = {"role": (0, 1.), "hand": (0, 0.)}


@lru_cache(maxsize=8)
def _areas(side):
    widths = np.diff(np.arange(4, dtype=int) * side // 3)
    return np.outer(widths, widths).ravel()


def private_density(local, side):
    """Known obstacle fraction with 32 prior cells at 15%, independently per rover.

    The nine north-up blocks have slightly different areas. Undo the observation
    scaling and round each count to its source integer before combining blocks.
    """
    block = local[..., 36:72].reshape((*local.shape[:-1], 9, 4))
    counts = np.rint(block[..., :2] * _areas(side)[:, None]).sum(axis=-2)
    return (counts[..., 1] + 4.8) / (counts[..., 0] + 32.)


class Motor:
    """Both proposal generators remember only the trajectory actually executed.

    A rover latches its own choice once. Its line-of-sight packet receiver can
    legitimately contribute labels to its private map before that decision.
    """
    def __init__(self, tick, cutoff):
        from . import ship_roles
        self.tick = np.asarray(tick)
        self.cutoff = np.asarray(cutoff, dtype=float)
        if self.tick.ndim > 1 or self.cutoff.ndim > 1 or self.tick.dtype.kind not in "iu":
            raise ValueError("Expected scalar or per-lane integer gate ticks and cutoffs")
        if (self.tick < 0).any() or not np.isfinite(self.cutoff).all() or (
                (self.cutoff < 0) | (self.cutoff > 1)).any():
            raise ValueError("Invalid gate tick or hazard fraction")
        self.role = ship_roles.load_motor("learned")
        self.hand = dense.load_motor("dense")
        self.env = None

    def motor(self, env, local, mask, u):
        if self.env is None or self.env() is not env:
            n = env.batch_size
            self.ticks = np.broadcast_to(self.tick, (n,))
            self.cuts = np.broadcast_to(self.cutoff, (n,))
            self.last = np.full(n, -1, dtype=int)
            self.latched = np.zeros(n, dtype=bool)
            self.use_hand = np.zeros((n, 3), dtype=bool)
            self.env = weakref.ref(env)
        # Clock is public and identical for the three rovers in each lane.
        now = np.rint(local[:, 0, 72] * env.horizon).astype(int)
        reset = (now == 0) | (now < self.last)
        self.latched[reset] = False
        self.use_hand[reset] = False
        due = (now >= self.ticks) & ~self.latched
        if due.any():
            self.use_hand[due] = private_density(local[due], env._side) >= self.cuts[due, None]
            self.latched[due] = True
        self.last = now
        ordinary = self.role.motor(env, local, mask, u)
        specialist = self.hand.motor(env, local, mask, u)
        return np.where(self.use_hand, specialist, ordinary)


def _settings():
    return {f"t{t}_p{round(100*c)}": (t, c) for t, c in product(TICKS, CUTOFFS)}


def load_motor(name="selected"):
    if name in CONTROLS:
        return Motor(*CONTROLS[name])
    if name != "selected":
        raise ValueError(f"Unknown field hybrid {name!r}")
    path = OUT / "selected.json"
    if slot_hand._hash(path) != (OUT / "selected.sha256").read_text().strip():
        raise ValueError("Field hybrid selection seal differs")
    chosen = json.loads(path.read_text())
    return Motor(*chosen["settings"])


def _episodes(job):
    from .slot_mission import evaluate
    split, ids, settings = job
    data = dense.pool(split)
    repeat_ids = np.tile(ids, len(settings))
    pairs = np.repeat([pair for _, pair in settings], len(ids), axis=0)
    model = Motor(pairs[:, 0].astype(int), pairs[:, 1])
    radio = slot_hand.HandPolicy(slot_hand.load_selected()["joint"])
    rows = evaluate(data[repeat_ids], radio, motor_policy=model,
                    map_ids=repeat_ids, batch=len(repeat_ids), draw=dense.DRAW)
    each = dense.COHORTS[split][1]
    return [dict(candidate=settings[i // len(ids)][0], density=dense.DENSITIES[r["map"] // each],
                 hand_rovers=int(model.use_hand[i].sum()), **r) for i, r in enumerate(rows)]


def _panel(split, options, workers):
    entries = list(options.items())
    count = len(dense.pool(split))
    jobs = [(split, np.arange(lo, min(count, lo+24)), entries[j:j+3])
            for lo in range(0, count, 24) for j in range(0, len(entries), 3)]
    with ProcessPoolExecutor(workers, initializer=slot_hand._worker_setup) as pool:
        rows = [r for pack in pool.map(_episodes, jobs) for r in pack]
    return sorted(rows, key=lambda r: (r["candidate"], r["map"]))


def _scores(rows):
    scores = dense.scores(rows)
    for result in scores:
        for i, density in enumerate(dense.DENSITIES):
            result[f"hand_fraction_{i}"] = float(np.mean(
                [r["hand_rovers"] / 3 for r in rows
                 if r["candidate"] == result["candidate"] and r["density"] == density]))
    return scores


def _best(scores, count):
    return [r["candidate"] for r in scores if r["candidate"] not in CONTROLS][:count]


def _file_hash(path):
    return (hashlib.sha256(path.read_bytes()).hexdigest()
            if path.suffix == ".npz" else slot_hand._hash(path))


def tune(workers):
    if (OUT / "selected.sha256").exists():
        raise FileExistsError("The field hybrid selection is sealed")
    OUT.mkdir(parents=True, exist_ok=True)
    options = {**_settings(), **CONTROLS}
    protocol = dict(navigators=["roles-learned", "h148"], radio="h252",
                    gate="Single private decision, smoothed terrain estimate (hazards+4.8)/(known+32) >= cutoff.",
                    selection="Top six hybrid settings by screen mixed joint, then top development mixed joint. Equal map weights across three equally sized density groups. Lexicographic candidate name breaks exact ties. Pure controls reported separately.",
                    draws=dense.DRAW, cohorts=dense.COHORTS, candidates=options)
    slot_hand._write(OUT / "protocol.json", protocol)
    for split in ("screen", "development"):
        rows = _panel(split, options, workers)
        scores = _scores(rows)
        slot_hand._csv(OUT / f"{split}_episodes.csv", rows)
        slot_hand._csv(OUT / f"{split}_scores.csv", scores)
        if split == "screen":
            options = {k: options[k] for k in [*_best(scores, 6), *CONTROLS]}
            slot_hand._write(OUT / "finalists.json", options)
    winner = _best(scores, 1)[0]
    sources = [Path("lunar/field_hybrid.py"), Path("lunar/ship_roles.py"),
               Path("native/ship_roles.cpp"), Path("native/team_planner.cpp"),
               Path("results/ship/roles/selected.json"), dense.ROOT / "selected.json",
               dense.ROOT / "selected.sha256", Path("lunar/ship_dense_hand.py"),
               Path("native/ship_dense_hand.cpp"), Path("native/features.cpp"),
               dense.ROOT / "screen.npz", dense.ROOT / "development.npz",
               Path("results/slot/hand/selected.json")]
    evidence = [*sources, *(OUT / f for f in ("protocol.json", "finalists.json",
                "screen_episodes.csv", "screen_scores.csv", "development_episodes.csv",
                "development_scores.csv"))]
    selection = dict(name=winner, settings=options[winner],
                     scores={r["candidate"]: r for r in scores if r["candidate"] in [winner, *CONTROLS]},
                     sha256={p.as_posix(): _file_hash(p) for p in evidence})
    slot_hand._write(OUT / "selected.json", selection)
    (OUT / "selected.sha256").write_bytes((slot_hand._hash(OUT / "selected.json") + "\n").encode())
    return winner


def verify():
    path = OUT / "selected.json"
    record = json.loads(path.read_text())
    load_motor()
    for name, wanted in record["sha256"].items():
        if _file_hash(Path(name)) != wanted:
            raise ValueError(f"Field calibration evidence differs: {name}")
    options = {**_settings(), **CONTROLS}
    for split in ("screen", "development"):
        expected = dense.pool(split)
        metadata = json.loads((dense.ROOT / f"{split}.json").read_text())
        with (OUT / f"{split}_episodes.csv").open(newline="") as stream:
            rows = [dict(r, **{k: float(r[k]) for k in (*dense.METRICS, "density")},
                         map=int(r["map"]), hand_rovers=int(r["hand_rovers"])) for r in csv.DictReader(stream)]
        if {r["candidate"] for r in rows} != set(options):
            raise ValueError("Field calibration candidate set differs")
        for key in options:
            sub = [r for r in rows if r["candidate"] == key]
            if ([r["map"] for r in sub] != list(range(len(expected)))
                    or [r["map_hash"] for r in sub] != metadata["ids"]):
                raise ValueError(f"Unpaired field calibration episodes for {key}")
        scores = _scores(rows)
        if split == "screen":
            options = {k: options[k] for k in [*_best(scores, 6), *CONTROLS]}
        elif _best(scores, 1)[0] != record["name"] or list(options[record["name"]]) != record["settings"]:
            raise ValueError("Field calibration ranking differs")
    return record["name"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "verify"))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    print(tune(args.workers) if args.action == "tune" else verify())
