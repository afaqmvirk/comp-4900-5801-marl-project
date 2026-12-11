"""Development and confirmation tooling for the learning-advantage study.

Development work uses its own map suites (results/advantage/maps/dev_*.npz). They are disjoint from
every earlier pool, and a later confirmation will use fresh suites generated only at freeze time.
Every development run is logged in results/advantage/dev/log.csv, whatever its outcome.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/advantage")
DEV = {"dev_standard": (.15, 98001, 128), "dev_dense": (.25, 98002, 128), "dev_sparse": (.08, 98003, 128)}
DEV_DRAW = 880001
HAND_512 = Path("results/decision/baselines_short")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seen_maps(exclude=()):
    from .maps import digest
    seen = set()
    skip = [Path("results/_scratch"), *map(Path, exclude)]
    for root in (Path("data"), Path("results")):
        for path in root.rglob("*.npz"):
            if any(s == path or s in path.parents for s in skip):
                continue
            try:
                with np.load(path, allow_pickle=False) as archive:
                    if "maps" in archive:
                        seen.update(digest(grid) for grid in archive["maps"])
            except (ValueError, OSError):
                continue
    return seen


def make_suites(suites, folder, side=64):
    """Generate suites with the original generator, skipping any map seen anywhere before."""
    from .maps import digest, make_map
    old = seen_maps(exclude=[Path(folder) / f"{name}.npz" for name in suites])
    info = {"previously_seen_maps": len(old)}
    for name, (density, split, count) in suites.items():
        path = Path(folder) / f"{name}.npz"
        if not path.exists():
            rng = np.random.default_rng(np.random.SeedSequence([58014900, split]))
            maps, skipped = [], 0
            while len(maps) < count:
                grid, _ = make_map(rng, side, density)
                if grid is None:
                    continue
                if digest(grid) in old:
                    skipped += 1
                    continue
                old.add(digest(grid))
                maps.append(grid)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, maps=np.stack(maps))
        array = np.load(path)["maps"]
        info[name] = {"split": split, "hazard_requested": density, "shape": list(array.shape),
                      "hazard_realized": float((array == 1).mean()), "sha256": sha(path)}
    return info


def hand_spec(folder=HAND_512):
    selection = json.loads((Path(folder) / "selected.json").read_text())
    if "winner" in selection:
        return selection["winner"]
    return selection["controllers"][selection["cross_family_winner"]]


def eval_primitive(checkpoint, pool, horizon=512, draw=DEV_DRAW):
    from .evaluate import evaluate
    return evaluate(pool, checkpoint, "learned", horizon=horizon, seed=draw, batch=64)


def eval_advised(checkpoint, pool, horizon=512, draw=DEV_DRAW):
    from .advised import evaluate, load
    from .maps import load_pool
    policy, _ = load(checkpoint)
    return evaluate(load_pool(pool), policy, horizon=horizon, seed=draw)


def eval_coordadv(checkpoint, pool, horizon=512, draw=DEV_DRAW):
    from .coord_advised import evaluate, load
    from .maps import load_pool
    policy, model = load(checkpoint)
    return evaluate(load_pool(pool), policy, model["coord"], horizon=horizon, seed=draw)


def eval_mapnet(checkpoint, pool, horizon=512, draw=DEV_DRAW, device="cpu"):
    from .mapnet import evaluate, load
    from .maps import load_pool
    policy, model = load(checkpoint, device)
    return evaluate(load_pool(pool), policy, model["coord"], horizon=horizon, seed=draw)


def eval_hand(spec, pool, horizon=512, draw=DEV_DRAW):
    from .hand_search import evaluate_spec
    from .maps import load_pool
    return evaluate_spec(spec, pool, tuple(range(len(load_pool(pool)))), horizon, draw)


def log_dev(record):
    path = ROOT / "dev" / "log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fields = ["name", "kind", "suite", "horizon", "coverage_auc", "coverage", "complete", "steps",
              "overlap", "relay_cells", "sends", "note"]
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(record)


def summarize(rows):
    keys = ("coverage_auc", "coverage", "complete", "steps", "overlap", "relay_cells", "sends")
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("dev-maps")
    ev = sub.add_parser("dev-eval")
    ev.add_argument("--kind", choices=["primitive", "advised", "coordadv", "mapnet", "hand"], required=True)
    ev.add_argument("--device", default="cpu")
    ev.add_argument("--hand", type=Path, default=HAND_512, help="folder holding selected.json")
    ev.add_argument("--checkpoint", type=Path)
    ev.add_argument("--name", required=True)
    ev.add_argument("--suites", nargs="+", default=list(DEV))
    ev.add_argument("--horizon", type=int, default=512)
    ev.add_argument("--note", default="")
    a = p.parse_args()
    if a.action == "dev-maps":
        info = make_suites(DEV, ROOT / "maps")
        (ROOT / "maps" / "dev.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info, indent=2))
        return
    import torch
    torch.set_num_threads(1)
    for suite in a.suites:
        pool = ROOT / "maps" / f"{suite}.npz"
        if a.kind == "primitive":
            rows = eval_primitive(a.checkpoint, pool, a.horizon)
        elif a.kind == "advised":
            rows = eval_advised(a.checkpoint, pool, a.horizon)
        elif a.kind == "coordadv":
            rows = eval_coordadv(a.checkpoint, pool, a.horizon)
        elif a.kind == "mapnet":
            rows = eval_mapnet(a.checkpoint, pool, a.horizon, device=a.device)
        else:
            rows = eval_hand(hand_spec(a.hand), pool, a.horizon)
        s = summarize(rows)
        log_dev({"name": a.name, "kind": a.kind, "suite": suite, "horizon": a.horizon, **s, "note": a.note})
        print(a.name, suite, {k: round(v, 4) for k, v in s.items()}, flush=True)


if __name__ == "__main__":
    main()
