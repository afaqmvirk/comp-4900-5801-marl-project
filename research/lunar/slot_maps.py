"""Build disjoint terrain cohorts for shared-radio scheduling and navigation."""
import json
from pathlib import Path
import numpy as np
from .maps import digest, load_pool, make_map

ROOT = Path("data/slot")
SPLITS = {"radio":(97713,192), "motion":(97733,192), "bandwidth":(97753,96)}
DRAWS = {"radio":(721301,721319),"motion":(721321,721337),"bandwidth":(721347,)}


def historical():
    pools = [p for p in Path("data").rglob("*.npz") if p.parent != ROOT]
    pools += list(Path("results/decision/terrain/maps").glob("*.npz"))
    return {digest(m) for p in pools for m in load_pool(p)}


def main():
    occupied = historical()
    ROOT.mkdir(exist_ok=True)
    manifest = {}
    for name,(split,count) in SPLITS.items():
        rng = np.random.default_rng(np.random.SeedSequence([58014900,split]))
        grids = []
        while len(grids)<count:
            m,_ = make_map(rng,64,.15)
            if m is None:
                continue
            key = digest(m)
            if key in occupied:
                raise ValueError("Repeated terrain")
            occupied.add(key)
            grids.append(m)
        maps = np.stack(grids)
        p = ROOT / f"{name}.npz"
        if p.exists() and digest(load_pool(p))!=digest(maps):
            raise ValueError(f"Frozen terrain changed: {p}")
        np.savez_compressed(p,maps=maps)
        manifest[name] = dict(split=split,count=count,sha256=digest(maps),ids=[digest(m) for m in maps],draws=DRAWS[name])
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Verified 480 new terrains")


if __name__=="__main__":
    main()
