"""A larger hand-rule search, so the hand baseline gets at least the tuning effort learning gets.

Families reuse lunar.decision_baselines.BaselineController (static, mixer, adaptive) and any extra
families registered in EXTRA. Search: seeded random candidates, a 12-map screen, a 48-map full
evaluation of the best screened candidates, then cross-entropy refinement rounds around the elite.
Every candidate and score is written to <out>/candidates.csv. Selection uses validation maps only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

QS = (4, 32, 128)


def _extra():
    from .hand_coord import Family as Coord
    from .hand_full import Family
    return {"full": Family(), "coord": Coord()}


EXTRA = _extra()


def evaluate_spec(spec, pool, map_ids, horizon, draw):
    from .decision_baselines import evaluate_maps
    from .maps import load_pool
    maps = load_pool(pool)[list(map_ids)]
    if spec["family"] in EXTRA:
        return EXTRA[spec["family"]](maps, spec, list(map_ids), horizon, draw)
    return evaluate_maps(maps, spec, map_ids=list(map_ids), draw_seed=draw, horizon=horizon, batch=48)


def score(job):
    spec, pool, map_ids, horizon, draw, metric = job
    rows = evaluate_spec(spec, pool, map_ids, horizon, draw)
    return {"id": spec["id"], "value": float(np.mean([r[metric] for r in rows])),
            "coverage_auc": float(np.mean([r["coverage_auc"] for r in rows])),
            "complete": float(np.mean([r["complete"] for r in rows])),
            "steps": float(np.mean([r["steps"] for r in rows]))}


def sample(rng, family, center=None, scale=1.0):
    """Draw one candidate. With center, perturb it (cross-entropy refinement)."""
    def cont(lo, hi, key):
        if center is None:
            return float(rng.uniform(lo, hi))
        return float(np.clip(center[key] + rng.normal(0, scale * (hi - lo) / 6), lo, hi))

    def pick(options, key):
        if center is not None and rng.random() > .25 * scale:
            return center[key]
        return options[rng.integers(len(options))]

    if family == "static":
        q = int(round(np.exp(cont(np.log(2), np.log(1024), "logq") if center is None else
                             np.clip(np.log(center["q"]) + rng.normal(0, scale), np.log(2), np.log(1024)))))
        return {"family": "static", "q": q}
    if family == "mixer":
        return {"family": "mixer", "votes": [cont(-3, 8, "v0") if center is None else
                                             float(np.clip(center["votes"][k] + rng.normal(0, scale * 11 / 6), -3, 8))
                                             for k in range(3)],
                "send_bias": cont(-6, 4, "send_bias"), "forward_bias": cont(-1, 4, "forward_bias")}
    if family == "adaptive":
        return {"family": "adaptive", "early_q": int(pick(QS, "early_q")), "late_q": int(pick(QS, "late_q")),
                "switch_time": cont(.2, 1.0, "switch_time"), "switch_known": cont(.4, 1.0, "switch_known"),
                "unstick": bool(pick((True, False), "unstick")),
                "peer_gain_cells": int(round(cont(0, 256, "peer_gain_cells")))}
    if family in EXTRA:
        return EXTRA[family].sample(rng, center, scale)
    raise ValueError(family)


def run(out, pool, families, n_random, top, rounds, per_round, horizon, draw, metric, workers, seed,
        screen_maps=None, full_maps=None, seed_restricted=True, seed_specs=()):
    """Screen on screen_maps maps of pool, evaluate finalists on full_maps maps (defaults: every 4th / all)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    from .maps import load_pool
    n_maps = len(load_pool(pool))
    screen_ids = tuple(range(screen_maps)) if screen_maps else tuple(range(0, n_maps, 4))
    full_ids = tuple(range(full_maps)) if full_maps else tuple(range(n_maps))
    sign = -1. if metric == "steps" else 1.
    specs, results = {}, {}
    log = (out / "candidates.csv").open("w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["stage", "id", "spec", "maps", "value", "coverage_auc", "complete", "steps"])

    def evaluate(stage, candidates, ids):
        jobs = [(c, pool, ids, horizon, draw, metric) for c in candidates]
        with ProcessPoolExecutor(workers) as ex:
            for c, r in zip(candidates, ex.map(score, jobs, chunksize=1)):
                results[(stage, c["id"])] = r
                writer.writerow([stage, c["id"], json.dumps(c), len(ids), r["value"], r["coverage_auc"],
                                 r["complete"], r["steps"]])
                log.flush()

    counter = 0

    def add(spec):
        nonlocal counter
        counter += 1
        spec = {**spec, "id": f"{spec['family']}-{counter:05d}"}
        specs[spec["id"]] = spec
        return spec

    from .decision_baselines import candidate_list
    from .hand_full import probe_seeds
    seeds = [add({k: v for k, v in c.items() if k != "id"}) for c in candidate_list()] if seed_restricted else []
    if "full" in families:
        seeds += [add(dict(c)) for c in probe_seeds()]
    if "coord" in families:
        from .hand_coord import PROTOTYPE
        seeds += [add(dict(PROTOTYPE)), add({**PROTOTYPE, "q_home": 128}), add({**PROTOTYPE, "beta": 0.0})]
    for path in seed_specs:
        # Earlier champions and finalists enter as seeds, so a wider search can only improve on them.
        chosen = json.loads((Path(path) / "selected.json").read_text())
        found = [r["spec"] for r in chosen.get("rescored", [])[:8]] or [chosen["winner"]]
        seeds += [add({k: v for k, v in s.items() if k != "id"}) for s in found]
    randoms = [add(sample(rng, families[i % len(families)])) for i in range(n_random)]
    evaluate("screen", seeds + randoms, screen_ids)
    ranked = sorted((c for c in seeds + randoms), key=lambda c: -sign * results[("screen", c["id"])]["value"])
    evaluate("full", ranked[:top], full_ids)
    for k in range(rounds):
        full = [specs[i] for (s, i) in results if s == "full"]
        elite = sorted(full, key=lambda c: -sign * results[("full", c["id"])]["value"])[:max(4, top // 4)]
        scale = .6 * (.7 ** k)
        fresh = [add(sample(rng, e["family"], e, scale)) for e in elite
                 for _ in range(max(1, per_round // len(elite)))]
        evaluate(f"cem{k}", fresh, screen_ids)
        best_fresh = sorted(fresh, key=lambda c: -sign * results[(f"cem{k}", c["id"])]["value"])[:top // 2]
        evaluate("full", best_fresh, full_ids)
    log.close()
    full = {i: r for (s, i), r in results.items() if s == "full"}
    winner = max(full, key=lambda i: sign * full[i]["value"])
    by_family = {}
    for i, r in full.items():
        f = specs[i]["family"]
        if f not in by_family or sign * r["value"] > sign * full[by_family[f]]["value"]:
            by_family[f] = i
    joint_steps = sum(len(screen_ids if s != "full" else full_ids) * horizon for (s, _i) in results)
    selection = {"pool": str(pool), "horizon": horizon, "draw_seed": draw, "metric": metric,
                 "screen_maps": len(screen_ids), "full_maps": len(full_ids),
                 "joint_steps_upper_bound": joint_steps,
                 "evaluated_candidates": len(results), "unique_specs": len(specs),
                 "winner": specs[winner], "winner_score": full[winner],
                 "family_winners": {f: {"spec": specs[i], "score": full[i]} for f, i in by_family.items()}}
    (out / "selected.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps({"winner": specs[winner], "score": full[winner], "evaluated": len(results)}, indent=2))
    return selection


def finalize(search, out, extra_pool, extra_maps, top, workers, extra_start=0):
    """Re-score the search's top validation candidates on extra training maps; pick by pooled mean."""
    search, out = Path(search), Path(out)
    selection = json.loads((search / "selected.json").read_text())
    horizon, draw, metric, pool = selection["horizon"], selection["draw_seed"], selection["metric"], selection["pool"]
    sign = -1. if metric == "steps" else 1.
    with (search / "candidates.csv").open(newline="", encoding="utf-8") as f:
        full = [r for r in csv.DictReader(f) if r["stage"] == "full"]
    best = {}
    for r in full:
        if r["id"] not in best or sign * float(r["value"]) > sign * float(best[r["id"]]["value"]):
            best[r["id"]] = r
    ranked = sorted(best.values(), key=lambda r: -sign * float(r["value"]))[:top]
    specs = [json.loads(r["spec"]) for r in ranked]
    from .maps import load_pool
    n_val = selection.get("full_maps") or len(load_pool(pool))
    extra_ids = tuple(range(extra_start, extra_start + extra_maps))
    jobs = [(s, extra_pool, extra_ids, horizon, draw, metric) for s in specs]
    with ProcessPoolExecutor(workers) as ex:
        extra = list(ex.map(score, jobs, chunksize=1))
    table = []
    for r, s, e in zip(ranked, specs, extra):
        pooled = (float(r["value"]) * n_val + e["value"] * extra_maps) / (n_val + extra_maps)
        table.append({"spec": s, "validation": float(r["value"]), "extra": e["value"], "pooled": pooled})
    table.sort(key=lambda t: -sign * t["pooled"])
    out.mkdir(parents=True, exist_ok=True)
    result = {"search": str(search), "search_selected_sha256": hashlib_sha(search / "selected.json"),
              "extra_pool": extra_pool, "extra_maps": extra_maps, "extra_start": extra_start,
              "search_pool": pool, "search_full_maps": n_val,
              "horizon": horizon, "draw_seed": draw, "metric": metric, "rescored": table,
              "winner": table[0]["spec"], "evaluations_in_search": selection["evaluated_candidates"]}
    (out / "selected.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"winner": table[0]["spec"], "pooled": table[0]["pooled"],
                      "validation": table[0]["validation"], "extra": table[0]["extra"]}, indent=2))
    return result


def hashlib_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main_finalize():
    p = argparse.ArgumentParser(description=finalize.__doc__)
    p.add_argument("--search", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra-pool", default="data/train64.npz")
    p.add_argument("--extra-maps", type=int, default=256)
    p.add_argument("--top", type=int, default=24)
    p.add_argument("--extra-start", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args(sys.argv[2:])
    finalize(a.search, a.out, a.extra_pool, a.extra_maps, a.top, a.workers, a.extra_start)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "finalize":
        return main_finalize()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--pool", default="data/val64.npz")
    p.add_argument("--families", nargs="+", default=["static", "mixer", "adaptive"])
    p.add_argument("--random", type=int, default=1500)
    p.add_argument("--top", type=int, default=64)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--per-round", type=int, default=128)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--draw", type=int, default=61513)
    p.add_argument("--metric", default="coverage_auc")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--screen-maps", type=int, default=0)
    p.add_argument("--full-maps", type=int, default=0)
    p.add_argument("--no-restricted-seeds", action="store_true")
    p.add_argument("--seed-specs", nargs="*", default=[], help="folders whose selected.json finalists seed the search")
    a = p.parse_args()
    run(a.out, a.pool, a.families, a.random, a.top, a.rounds, a.per_round, a.horizon, a.draw, a.metric,
        a.workers, a.seed, a.screen_maps or None, a.full_maps or None, not a.no_restricted_seeds, a.seed_specs)


if __name__ == "__main__":
    main()
