"""Learn a decentralized one-bit scheduling policy from completed mapping missions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .maps import load_pool


SEEDS = (173, 269, 397, 557, 677, 809, 947, 1103)
ROOT = Path("results/slot/training")
TRAIN, VAL = Path("data/train64.npz"), Path("data/val64.npz")
GENERATIONS, POPULATION, MAPS = 7, 20, 24
ELITES, NAVIGATOR, VAL_DRAW = 5, 101, 331711
FEATURES = ("log_pending", "log_pending_pois", "direct", "direct_x_pending",
            "direct_x_pois", "recent_direct_x_pending", "direct_x_link_onset",
            "log_age", "unsent_x_peer_only", "empty", "peer_x_direct",
            "known_x_pending", "late_x_pending", "late_x_direct",
            "phase", "recent_direct_x_pois")
N = len(FEATURES)
TERMS = (*FEATURES, "encode_threshold", "receive_mid", "log_receive_gap",
         "receive_mid_x_direct", "receive_mid_x_phase", "encode_threshold_x_phase")
# The prior is weakly monotone in private physical quantities. All terms, biases
# and thresholds are then optimized from terminal rewards with both signs allowed.
PRIOR = np.array([.50, .35, .35, .35, .25, .05, .05, .10, -.15, -.55, .00,
                  .00, .00, .00, .00, .00, 1., .95, -.65, .00, .00, .00])
SPREAD = np.array([.45, .45, .55, .45, .45, .35, .40, .40, .40, .50, .35,
                   .45, .35, .35, .25, .40, .65, .65, .65, .45, .35, .40])
ENDPOINTS = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois",
             "contested", "requester_wins", "bit_one")
PLAN = dict(
    task="Physical rover mapping with a shared periodic radio broadcast slot",
    search="Diagonal cross-entropy method using paired full mission terminal outcomes",
    fit="Training maps only; no imitation labels, oracle actions, or handcrafted opponent",
    features=TERMS, prior=PRIOR.tolist(), initial_spread=SPREAD.tolist(), seeds=SEEDS,
    population=POPULATION, generations=GENERATIONS, train_maps_each=MAPS, elite_count=ELITES,
    smoothing=.65, spread_floor=.20, candidate_chunk=5, train_pool=str(TRAIN.as_posix()),
    validation_pool=str(VAL.as_posix()), train_rng="numpy PCG64 SeedSequence([747101, seed])",
    private="Each callback sees only the current role's eight fixed private inputs plus binary phase; receiver also sees one bit.",
    navigation_seed=NAVIGATOR, validation_draw=VAL_DRAW, horizon=512, team_size=3, period=8,
    train_endpoints=ENDPOINTS, objective="0.5*(final lander coverage + final lander POI fraction)",
    selection="Every generation the highest training-return candidate and the updated center enter frozen 48-map validation. Select highest mean objective; earlier entry wins ties. Publish every training seed.",
)


def sha(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    temp.replace(path)


def protocol():
    path = ROOT / "protocol.json"
    specification = dict(PLAN, terrain_sha256={p.as_posix():sha(p) for p in (TRAIN, VAL)})
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(specification)):
            raise ValueError("Protocol differs from the archived version")
    else:
        write_json(path, specification)


class Scheduler:
    """One shared priority model; accepts one parameter vector or one per lane."""
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=np.float64)
        if self.weights.ndim not in (1, 2) or self.weights.shape[-1] != len(TERMS):
            raise ValueError("Invalid scheduler parameter dimensions")
        if not np.isfinite(self.weights).all():
            raise ValueError("Scheduler contains non-finite parameters")

    def priority(self, context, private):
        pending, pois, direct, peer, recent, age, elapsed, known = private.T
        u = np.log1p(pending)/np.log(64.)
        p = np.log1p(pois)/np.log(8.)
        terms = np.stack((u, p, direct, direct*u, direct*p, recent*u, direct*(1.-recent),
                          np.log1p(age)/np.log(32.), (age<16)*peer*(1.-direct), pending==0,
                          peer*direct, known*u, context*u, context*direct, elapsed, recent*p), axis=-1)
        return np.sum(self.weights[..., :N]*terms, axis=-1)

    def encode(self, context, private):
        w = self.weights
        threshold = w[..., N] + w[..., N+5]*context
        return (self.priority(context, private)>threshold).astype(np.uint8)

    def grant(self, context, private, bit):
        w = self.weights
        mid = w[..., N+1] + w[..., N+3]*private[:, 2] + w[..., N+4]*context
        gap = np.logaddexp(0., w[..., N+2])
        return self.priority(context, private) < mid + (2.*bit-1.)*gap


def load_policy(seed):
    record = json.loads((ROOT / str(seed) / "best.json").read_text())
    if record["seed"] != seed or record["terms"] != list(TERMS):
        raise ValueError("Unexpected learned protocol or parameter ordering")
    return Scheduler(record["weights"])


def population_outcomes(pool, ids, vectors, draw, chunk=5):
    from .slot_mission import evaluate
    output = []
    for start in range(0, len(vectors), chunk):
        block = vectors[start:start+chunk]
        lane_ids = np.tile(ids, len(block))
        model = Scheduler(np.repeat(block, len(ids), axis=0))
        rows = evaluate(pool[lane_ids], model, navigator_seed=NAVIGATOR, draw=int(draw),
                        map_ids=lane_ids, batch=len(lane_ids))
        if [r["map"] for r in rows] != lane_ids.tolist():
            raise RuntimeError("Candidate or map lane ordering changed")
        values = np.array([[row[key] for key in ENDPOINTS] for row in rows], dtype=np.float64)
        output.extend(values.reshape(len(block), len(ids), len(ENDPOINTS)))
    return np.array(output)


def fit(seed):
    if seed not in SEEDS:
        raise ValueError("Unregistered seed")
    directory = ROOT / str(seed)
    if (directory / "complete.json").exists():
        verify(seed)
        return
    directory.mkdir(parents=True, exist_ok=True)
    train, val = load_pool(TRAIN), load_pool(VAL)
    val_ids = np.arange(len(val))
    rng = np.random.default_rng(np.random.SeedSequence([747101, seed]))
    center = PRIOR + .30*SPREAD*rng.standard_normal(len(TERMS))
    scale = SPREAD.copy()
    incumbent = center.copy()
    start = time.perf_counter()
    best = None
    for gen in range(GENERATIONS):
        # Opposite Gaussian perturbations share terrain and motor randomness.
        eps = rng.standard_normal(((POPULATION-2)//2, len(TERMS)))
        population = np.vstack((center, incumbent, center+eps*scale, center-eps*scale))
        ids = rng.choice(len(train), MAPS, replace=False)
        draw = int(rng.integers(1, 2**31))
        scores = population_outcomes(train, ids, population, draw)
        rank = np.argsort(-scores[:, :, 0].mean(1), kind="stable")
        incumbent = population[rank[0]].copy()
        elite = population[rank[:ELITES]]
        new_center = .35*center + .65*elite.mean(0)
        new_scale = np.maximum(.20*SPREAD, .35*scale + .65*elite.std(0))
        finalists = np.stack((incumbent, new_center))
        validation = population_outcomes(val, val_ids, finalists, VAL_DRAW)
        path = directory / f"generation_{gen:02d}.npz"
        np.savez_compressed(path, ids=ids, draw=draw, center=center, scale=scale,
                            population=population, outcomes=scores, rank=rank, new_center=new_center,
                            new_scale=new_scale, finalists=finalists, validation=validation)
        for kind, (weights, result) in enumerate(zip(finalists, validation)):
            means = dict(zip(ENDPOINTS, result.mean(0).tolist()))
            if best is None or means["objective"]>best["validation"]["objective"]:
                best = dict(seed=seed, generation=gen, candidate=("train_winner","updated_center")[kind],
                            terms=list(TERMS), weights=weights.tolist(), validation=means,
                            validation_maps=len(val), draw=VAL_DRAW)
                write_json(directory / "best.json", best)
        center, scale = new_center, new_scale
        print(f"seed {seed} gen {gen+1}/{GENERATIONS} val {best['validation']['objective']:.6f} elapsed {time.perf_counter()-start:.1f}s", flush=True)
    verify(seed, replay=True)
    paths = sorted(directory.glob("generation_*.npz")) + [directory/"best.json"]
    write_json(directory/"complete.json", dict(seed=seed, seconds=time.perf_counter()-start,
               train_missions=POPULATION*MAPS*GENERATIONS, validation_missions=2*len(val)*GENERATIONS,
               verification_missions=len(val), terminal_ticks_per_mission=512,
               checksums={p.name:sha(p) for p in paths}, protocol_sha256=sha(ROOT/"protocol.json")))


def verify(seed, replay=False):
    directory = ROOT / str(seed)
    winner = json.loads((directory/"best.json").read_text())
    valid_records = []
    for gen in range(GENERATIONS):
        with np.load(directory / f"generation_{gen:02d}.npz", allow_pickle=False) as item:
            training, validation = item["outcomes"], item["validation"]
            assert training.shape==(POPULATION, MAPS, len(ENDPOINTS))
            np.testing.assert_allclose((training[...,1]+training[...,2])/2, training[...,0], atol=1e-7)
            best_train = int(training[...,0].mean(1).argmax())
            np.testing.assert_array_equal(item["finalists"][0], item["population"][best_train])
            for i in range(2):
                valid_records.append((validation[i].mean(0)[0], gen, i, validation[i], item["finalists"][i]))
    score, gen, which, outcomes, weights = max(valid_records, key=lambda row:row[0])
    assert (gen, ("train_winner","updated_center")[which]) == (winner["generation"], winner["candidate"])
    np.testing.assert_array_equal(weights, load_policy(seed).weights)
    np.testing.assert_array_equal(outcomes.mean(0), [winner["validation"][k] for k in ENDPOINTS])
    if replay:
        from .slot_mission import evaluate
        rows = evaluate(load_pool(VAL), load_policy(seed), navigator_seed=NAVIGATOR, draw=VAL_DRAW, batch=16)
        np.testing.assert_array_equal([[row[k] for k in ENDPOINTS] for row in rows], outcomes)
    complete = directory/"complete.json"
    if complete.exists():
        record = json.loads(complete.read_text())
        assert record["protocol_sha256"] == sha(ROOT/"protocol.json")
        assert all(sha(directory/key)==value for key,value in record["checksums"].items())


def child(seed):
    settings = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, "-m", "lunar.slot_learn", "fit", "--seed", str(seed)], env=settings,
                   check=True, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("prepare","fit","train","verify"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    protocol()
    if args.operation=="fit":
        if args.seed is None:
            p.error("fit requires --seed")
        fit(args.seed)
    elif args.operation=="train":
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(child, SEEDS if args.seed is None else (args.seed,)))
        if all((ROOT/str(s)/"complete.json").exists() for s in SEEDS):
            for seed in SEEDS:
                verify(seed)
            scores = [json.loads((ROOT/str(s)/"best.json").read_text())["validation"] for s in SEEDS]
            write_json(ROOT/"summary.json", dict(seeds=list(SEEDS), selected_by="validation objective per seed",
                       validation=scores, mean={k:float(np.mean([r[k] for r in scores])) for k in ENDPOINTS},
                       best_sha256={str(s):sha(ROOT/str(s)/"best.json") for s in SEEDS},
                       trainer_sha256=sha(Path(__file__))))
    elif args.operation=="verify":
        for seed in SEEDS if args.seed is None else (args.seed,):
            verify(seed, args.replay)
        print("Selection, seals and requested replays verified.", flush=True)


if __name__=="__main__":
    main()
