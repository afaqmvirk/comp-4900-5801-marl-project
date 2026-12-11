"""Rebuild the disjoint terrain pool for the learned-decision confirmation."""
import json
from pathlib import Path

import numpy as np

from .maps import digest, load_pool, make_map

DATA = Path("data/decision")
MAPS = DATA / "confirm64.npz"
COUNT = 256
ENTROPY = (58014900, 86273)
DRAWS = (625017, 625019)


def audit(maps):
    known = {digest(m) for folder in (Path("data"), Path("data/extension"))
             for path in folder.glob("*.npz") for m in load_pool(path)}
    ids = [digest(m) for m in maps]
    if maps.shape != (COUNT, 64, 64) or len(set(ids)) != COUNT or known.intersection(ids):
        raise ValueError("Unexpected terrain or overlap with a previous split")
    return ids


def main():
    rng = np.random.default_rng(np.random.SeedSequence(ENTROPY))
    grids = []
    rejected = 0
    while len(grids) < COUNT:
        grid, _ = make_map(rng, 64, .15)
        if grid is None:
            rejected += 1
        else:
            grids.append(grid)
    maps = np.stack(grids)
    ids = audit(maps)
    DATA.mkdir(exist_ok=True)
    if MAPS.exists() and digest(load_pool(MAPS)) != digest(maps):
        raise ValueError("Existing terrain file differs from frozen specification")
    np.savez_compressed(MAPS, maps=maps)
    record = {"entropy": ENTROPY, "shape": maps.shape, "rejected": rejected,
              "draws": DRAWS, "sha256": digest(maps), "map_ids": ids}
    (DATA / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Validated {len(ids)} new, distinct terrains.")


if __name__ == "__main__":
    main()
