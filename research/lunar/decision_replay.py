"""Replay archived navigation episodes outside their original vectorized batches."""

import argparse
import hashlib
import json

import numpy as np
import torch

from .decision_baselines import BaselineController
from .decision_experiment import (
    GUIDED, HORIZONS, PRIMITIVE, ROOT, Tables, actor, compose, environment,
    file_sha, pick, probabilities, read_csv, table_path,
)
from .decision_maps import DRAWS, MAPS
from .env import METRICS
from .hybrid import GuidedEnv
from .maps import digest, load_pool


RECEIPT = ROOT / "single_lane_verification.json"
LEARNED = ("trained", "compressed", "reset", "trained_move", "trained_send")
HAND = ("static_q", "static", "mixer", "adaptive", "short_static", "short_mixer", "short_adaptive")
TOLERANCE = 1.e-10


def cases(guided_hand):
    for method_index, method in enumerate((*LEARNED, *HAND)):
        seeds = PRIMITIVE if method in LEARNED else (0,)
        for seed_index, seed in enumerate(seeds):
            map_id = (31 + 17*seed_index + 19*method_index) % 256
            draw = DRAWS[(seed_index + method_index) % len(DRAWS)]
            yield "primitive", method, seed, map_id, draw
    yield "guided", "trained", GUIDED[0], 31, DRAWS[0]
    if guided_hand:
        yield "guided", guided_hand, 0, 31, DRAWS[0]


def run_case(maps, seal, task, method, seed, map_id, draw):
    path = ROOT / "episodes" / task / method / str(seed) / f"{draw}.csv"
    rows = [r for r in read_csv(path) if int(r["map"]) == map_id]
    map_hash = digest(maps[map_id])
    if len(rows) != 1 or (rows[0]["map_hash"], int(rows[0]["draw"])) != (map_hash, draw):
        raise ValueError(f"Archived episode identity differs in {path} map {map_id}")
    table, policy = None, None
    if method in ("trained", "reset", "trained_move", "trained_send"):
        policy = actor(task, seed, trained=method != "reset")
    if method in ("compressed", "trained_move", "trained_send"):
        with np.load(table_path(task, seed)) as archive:
            table = Tables(task, archive["sums"], archive["counts"])
    hand_spec = seal["hand"].get(method)
    horizon = HORIZONS[task]
    env = GuidedEnv(1, q=32, horizon=horizon) if hand_spec else environment(task, 1)
    with env:
        env.reset(maps[map_id:map_id+1])
        hand = BaselineController(env, hand_spec) if hand_spec else None
        # Preserve this terrain's original draw ID while running it alone.
        rng = np.random.default_rng(np.random.SeedSequence([draw, map_id]))
        for _ in range(horizon):
            u = rng.random((1, 3))
            if hand:
                actions = hand.actions(u)
            elif method == "static_q":
                actions = env.heuristic(seal["short_q"])
            else:
                local, mask = env.local()
                if table is None:
                    actions = policy.act(local, mask, uniforms=u)
                else:
                    p = table.probabilities(local, mask)
                    if method == "trained_send":
                        p = compose(probabilities(policy, local, mask), p)
                    elif method == "trained_move":
                        p = compose(p, probabilities(policy, local, mask))
                    actions = pick(p, u)
            _, done = env.step(actions)
            if done[0]:
                break
        result = env.metrics()
    archived = np.array([float(rows[0][k]) for k in METRICS])
    rerun = np.array([result[k][0] for k in METRICS])
    np.testing.assert_allclose(rerun, archived, rtol=0, atol=TOLERANCE,
                               err_msg=f"{task}, {method}, seed {seed}, map {map_id}, draw {draw}")
    return {"task": task, "method": method, "seed": seed, "map": map_id, "draw": draw,
            "map_sha256": map_hash, "episode_file_sha256": file_sha(path),
            "archived_metrics_sha256": hashlib.sha256(archived.astype("<f8").tobytes()).hexdigest(),
            "max_abs_error": float(np.abs(rerun-archived).max())}


def build(guided_hand):
    torch.set_num_threads(1)
    seal_path = ROOT / "navigation_seal.json"
    seal = json.loads(seal_path.read_text())
    for name, expected in seal["sources"].items():
        if file_sha(name) != expected:
            raise ValueError(f"Navigation seal input has changed: {name}")
    maps = load_pool(MAPS)
    if guided_hand == "winner":
        guided_hand = seal["validation_winner"]["guided"]
    records = [run_case(maps, seal, *case) for case in cases(guided_hand)]
    return {"training_or_tuning": False, "batch_size": 1, "absolute_tolerance": TOLERANCE,
            "metrics": list(METRICS), "navigation_seal_sha256": file_sha(seal_path),
            "terrain_raw_sha256": digest(maps), "guided_hand": guided_hand,
            "primitive_cases": 57, "total_cases": len(records), "metric_checks": len(records)*len(METRICS),
            "cases": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Save a successful audit receipt")
    p.add_argument("--guided-hand", nargs="?", const="winner", choices=("winner", "static", "mixer", "adaptive"),
                   help="Include a frozen guided hand controller when writing a receipt")
    a = p.parse_args()
    if a.guided_hand and not a.write:
        p.error("Default verification uses the cases recorded in the receipt")
    previous = None if a.write else json.loads(RECEIPT.read_text())
    result = build(a.guided_hand if a.write else previous["guided_hand"])
    if a.write:
        tmp = RECEIPT.with_suffix(".partial")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp.replace(RECEIPT)
    else:
        # Two hosts may have different roundoff well inside the declared absolute
        # tolerance. run_case checks each value before the evidence identities are compared.
        for record in (*previous["cases"], *result["cases"]):
            record.pop("max_abs_error")
        if result != previous:
            raise ValueError("Replay identities, audited metrics or evidence hashes differ from the receipt")
    print(f"Verified {result['total_cases']} single-lane episodes and {result['metric_checks']} metrics.", flush=True)


if __name__ == "__main__":
    main()
