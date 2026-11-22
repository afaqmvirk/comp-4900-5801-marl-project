"""Produce the follow-up suites, excluding every previously used terrain."""

import json
from pathlib import Path

import numpy as np

from .maps import digest, load_pool, make_map


DATA = Path("data/extension")
SPLITS = {"confirm16": (16, 7319, 200), "confirm64": (64, 7321, 200),
          "endurance64": (64, 7333, 100), "dispatch16": (16, 7349, 200)}
DRAW_SEED = 993017


def main():
    original = json.loads(Path("data/manifest.json").read_text())
    used = {digest(m) for suite in original for m in load_pool(Path("data")/f"{suite}.npz")}
    metadata = {}
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (side, split, count) in SPLITS.items():
        rng = np.random.default_rng(np.random.SeedSequence([58014900, split]))
        maps, rejected = [], 0
        while len(maps) < count:
            grid, _ = make_map(rng, side, .15)
            if grid is None:
                rejected += 1
                continue
            h = digest(grid)
            if h in used:
                raise ValueError(f"duplicate map in confirmation suite {name}")
            used.add(h)
            maps.append(grid)
        array = np.stack(maps)
        target = DATA/f"{name}.npz"
        if target.exists() and digest(load_pool(target)) != digest(array):
            raise ValueError(f"Existing suite differs: {target}")
        np.savez_compressed(target, maps=array)
        metadata[name] = {"entropy":[58014900,split], "size":side, "maps":len(array),
                          "sha256_terrain":digest(array),"rejected":rejected,
                          "mean_hazard_fraction":float((array==1).mean())}
    (DATA/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
