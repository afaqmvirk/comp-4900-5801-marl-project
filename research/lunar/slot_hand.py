"""Validation selection for decentralized one-bit radio schedulers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from .maps import digest, load_pool

ROOT = Path("results/slot/hand")
POOL = Path("data/val64.npz")
NAV = 101
DRAW = 331711
SCREEN = tuple(range(0, 48, 4))
FULL = tuple(range(48))
FIELDS = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois",
          "coverage_auc", "sends", "contested", "requester_wins", "bit_one")
RANK = {"joint": ("objective", "coverage", "poi_coverage"),
        "terrain": ("coverage", "objective", "poi_coverage"),
        "poi": ("poi_coverage", "objective", "coverage")}


class HandPolicy:
    """The holder receives one binary decision and evaluates only its own score."""
    def __init__(self, spec):
        self.spec = spec

    def _score(self, x):
        p = self.spec
        targets, pois, direct, peer, recent, age, elapsed, known = x.T
        # The nominal design has about 17 target cells per POI.
        weight = p["science"]
        payload = (1. - weight) * targets + weight * 17. * pois
        if p["novelty"]:
            # Known fraction is the private map feature (including known hazards).
            outstanding = np.clip(targets / (64. + 4096. * known), 0., 1.)
            payload = payload * (1. + p["novelty"] * outstanding)
        direct_value = payload * (1. + p["scarcity"] * (1. - recent))
        direct_value += p["contact_bonus"] * (payload > 0)
        relay_value = p["relay"] * payload
        if p["repeat"]:
            # Direct ACKs clear local backlog. Peer deliveries can repeat it.
            relay_value *= .125 + .875 * np.minimum(age / 24., 1.)
        if p["deadline"]:
            relay_value *= np.minimum((1. - elapsed) * 4., 1.)
        return np.where(direct > .5, direct_value, peer * relay_value)

    def _cut(self, context):
        return self.spec["cut"] * np.where(context, self.spec["late_cut"], 1.)

    def encode(self, context, private):
        kind = self.spec["kind"]
        if kind == "score":
            return (self._score(private) >= self._cut(context)).astype(np.uint8)
        if kind == "direct":
            return ((private[:, 2] > .5) & (private[:, 0] > 0)).astype(np.uint8)
        if kind == "science":
            return ((private[:, 1] > 0) & (private[:, 2] > .5)).astype(np.uint8)
        return np.full(len(private), kind == "requester", dtype=np.uint8)

    def grant(self, context, private, bit):
        kind = self.spec["kind"]
        if kind == "score":
            boundary = np.where(bit, self.spec["high"], self.spec["low"])
            return self._score(private) < self._cut(context) * boundary
        if kind in ("direct", "science"):
            return np.asarray(bit, bool) & ~self.encode(context, private).astype(bool)
        if kind == "coin":
            # The mission supplies a fresh coin keyed to map, stream and slot.
            return np.asarray(bit, bool)
        return np.full(len(private), kind == "requester", dtype=bool)


def bank():
    candidates = []

    def add(group, **keys):
        candidates.append(dict(id=f"h{len(candidates):03d}", group=group, **keys))

    for kind in ("holder", "requester", "coin", "direct", "science"):
        add("controls", kind=kind, bit_mode="coin" if kind == "coin" else "true")

    def score(group, science, relay, cut, low, high, **extra):
        spec = dict(kind="score", bit_mode="true", science=science, relay=relay,
                    cut=cut, low=low, high=high, late_cut=1., novelty=0.,
                    scarcity=0., repeat=False, deadline=False, contact_bonus=0.)
        spec.update(extra)
        add(group, **spec)

    for science, relay, cut, (low, high) in product(
            (0., .25, .5, .75, 1.), (0., .25, .65, 1.), (4., 16., 48., 128., 320.),
            ((.15, 1.75), (.5, 3.))):
        score("payload", science, relay, cut, low, high)

    profiles = {
        "novelty": dict(novelty=2.),
        "scarce_contact": dict(scarcity=2., contact_bonus=12.),
        "relay_cooldown": dict(repeat=True, deadline=True),
        "urgency": dict(scarcity=2., repeat=True, deadline=True, late_cut=.4),
        "late_reserve": dict(novelty=1., repeat=True, deadline=True, late_cut=2.),
        "contact_priority": dict(contact_bonus=64., repeat=True),
    }
    for group, mod in profiles.items():
        for science, relay, cut in product((0., .5, 1.), (.15, .65), (12., 48., 144.)):
            score(group, science, relay, cut, .3, 2.1, **mod)
    return candidates


def ranking(rows, endpoint):
    return sorted(rows, key=lambda row: tuple(-row[k] for k in RANK[endpoint]) + (row["id"],))


def shortlist(specs, rows, episodes):
    # Many combinations can induce identical validation trajectories. Retain
    # different deliveries before spending additional compute on tied copies.
    control = {p["id"] for p in specs if p["group"] == "controls"}
    selected = set(control)
    signatures = {}
    for row in episodes:
        signatures.setdefault(row["id"], []).append((row["map"], row["unique_cells"], row["unique_pois"]))
    groups = {p["id"]: p["group"] for p in specs}
    for endpoint in RANK:
        seen = set()
        for row in ranking(rows, endpoint):
            signature = tuple(sorted(signatures[row["id"]]))
            if signature in seen:
                continue
            seen.add(signature)
            selected.add(row["id"])
            if len(seen) == 12:
                break
    for group in sorted(set(groups.values()) - {"controls"}):
        selected.add(ranking([row for row in rows if groups[row["id"]] == group], "joint")[0]["id"])
    return [p for p in specs if p["id"] in selected]


class _PackedPolicy:
    """Evaluate several independently acting candidates in a single simulator batch."""
    def __init__(self, specs, lanes):
        self.policies = [HandPolicy(p) for p in specs]
        self.lanes = lanes

    def _apply(self, method, *args):
        pieces = []
        for i, policy in enumerate(self.policies):
            sl = slice(i * self.lanes, (i + 1) * self.lanes)
            pieces.append(getattr(policy, method)(*(a[sl] for a in args)))
        return np.concatenate(pieces)

    def encode(self, context, private):
        return self._apply("encode", context, private)

    def grant(self, context, private, bit):
        return self._apply("grant", context, private, bit)


def _worker_setup():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    else:
        os.nice(3)


def _run_chunk(args):
    from .slot_mission import evaluate
    specs, ids = args
    grids = load_pool(POOL)[list(ids)]
    repeated = np.tile(grids, (len(specs), 1, 1))
    rows = evaluate(repeated, _PackedPolicy(specs, len(ids)), map_ids=np.tile(ids, len(specs)),
                    navigator_seed=NAV, draw=DRAW, period=8, horizon=512,
                    batch=len(repeated), bit_mode=specs[0]["bit_mode"])
    return [dict(id=specs[i // len(ids)]["id"], **r) for i, r in enumerate(rows)]


def _simulate(executor, specs, ids):
    pack = max(1, 84 // len(ids))
    tasks = []
    for mode in ("true", "coin"):
        group = [s for s in specs if s["bit_mode"] == mode]
        tasks.extend((group[i:i+pack], ids) for i in range(0, len(group), pack))
    return [row for chunk in executor.map(_run_chunk, tasks) for row in chunk]


def summarize(specs, episodes, stage):
    result = []
    for spec in specs:
        rows = sorted((r for r in episodes if r["id"] == spec["id"]), key=lambda r: r["map"])
        expected = SCREEN if stage == "screen" else FULL
        if tuple(r["map"] for r in rows) != expected:
            raise ValueError(f"Missing or duplicate validation episode for {spec['id']}")
        result.append(dict(id=spec["id"], group=spec["group"], stage=stage, maps=len(rows),
                           **{k: float(np.mean([r[k] for r in rows])) for k in FIELDS}))
    return result


def _write(path, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _csv(path, rows):
    with path.with_suffix(".partial").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".partial").replace(path)


def _hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tune(workers):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four workers")
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "selected.sha256").exists():
        raise FileExistsError("The validation selection is sealed")
    specs = bank()
    _write(ROOT / "candidates.json", specs)
    protocol = dict(pool=POOL.as_posix(), validation_sha256=digest(load_pool(POOL)), navigator=NAV,
                    draw=DRAW, horizon=512, period=8, screen_ids=SCREEN,
                    finalists="Top 12 unique delivery signatures per endpoint, all five controls, and top joint per profile",
                    final_ids=FULL, ranks=RANK, tie_break="Earliest stable candidate ID", candidates=len(specs))
    _write(ROOT / "protocol.json", protocol)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_setup) as executor:
        screen = _simulate(executor, specs, SCREEN)
        screen_scores = summarize(specs, screen, "screen")
        _csv(ROOT / "screen_scores.csv", screen_scores)
        _csv(ROOT / "screen_episodes.csv", sorted(screen, key=lambda r: (r["id"], r["map"])))
        finalists = shortlist(specs, screen_scores, screen)
        ids = {s["id"] for s in finalists}
        remaining = tuple(i for i in FULL if i not in SCREEN)
        print(f"{len(specs)} screened; {len(finalists)} finalists", flush=True)
        extra = _simulate(executor, finalists, remaining)
    final = sorted([r for r in screen if r["id"] in ids] + extra, key=lambda r: (r["id"], r["map"]))
    scores = summarize(finalists, final, "final")
    _csv(ROOT / "final_scores.csv", scores)
    _csv(ROOT / "final_episodes.csv", final)
    indexed = {p["id"]: p for p in finalists}
    best = {e: ranking(scores, e)[0] for e in RANK}
    outputs = ("candidates.json", "protocol.json", "screen_scores.csv", "screen_episodes.csv",
               "final_scores.csv", "final_episodes.csv")
    _write(ROOT / "selected.json", dict(protocol=protocol, finalists=len(scores),
           selected={e: indexed[r["id"]] for e, r in best.items()}, validation=best,
           files={p: _hash(ROOT / p) for p in outputs}, policy_sha256=_hash(Path(__file__))))
    (ROOT / "selected.sha256").write_bytes((_hash(ROOT / "selected.json") + "\n").encode())
    print(json.dumps(best, indent=2))


def load_selected(path=ROOT):
    path = Path(path)
    selected = path / "selected.json"
    if _hash(selected) != (path / "selected.sha256").read_text().strip():
        raise ValueError("The handwritten radio selection seal differs")
    record = json.loads(selected.read_text())
    if record["policy_sha256"] != _hash(Path(__file__)):
        raise ValueError("The handwritten radio policy source differs from selection")
    return record["selected"]


def verify():
    selected = load_selected()
    record = json.loads((ROOT / "selected.json").read_text())
    if digest(load_pool(POOL)) != record["protocol"]["validation_sha256"]:
        raise ValueError("Validation terrain hash differs")
    for file, expected in record["files"].items():
        if _hash(ROOT / file) != expected:
            raise ValueError(f"Validation evidence differs in {file}")
    if json.loads((ROOT / "candidates.json").read_text()) != bank():
        raise ValueError("Candidate bank differs")
    def read_episodes(name):
        with (ROOT / name).open(newline="") as f:
            return [dict(id=r["id"], map=int(r["map"]), **{k: float(r[k]) for k in FIELDS})
                    for r in csv.DictReader(f)]
    specs = bank()
    before = read_episodes("screen_episodes.csv")
    finalists = shortlist(specs, summarize(specs, before, "screen"), before)
    full = summarize(finalists, read_episodes("final_episodes.csv"), "final")
    if any(ranking(full, e)[0] != record["validation"][e] or
           selected[e] not in finalists or selected[e]["id"] != record["validation"][e]["id"] for e in RANK):
        raise ValueError("Validation ranks differ from selected policies")
    return {e: p["id"] for e, p in selected.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tune", "verify"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "tune":
        tune(args.workers)
    else:
        print(verify())
