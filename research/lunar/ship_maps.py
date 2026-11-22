"""Generate development and confirmation terrains, excluding every historical terrain."""
import argparse
from pathlib import Path
import numpy as np
from .maps import make_map, load_pool, digest
from .ship_mission import ROOT, read, save

SUITES={"development":(127001,192,.15),"nominal":(127101,768,.15),
        "sparse":(127111,128,.08),"dense":(127121,128,.25)}
POOLS=ROOT/"pools"


def historical_hashes():
    paths=set(Path("data").rglob("*.npz"))
    paths.update(Path("results/decision/terrain/maps").glob("*.npz"))
    paths.update(Path("results/slot").rglob("maps.npz"))
    return {digest(g) for p in paths for g in load_pool(p)}


def prepare(names):
    used=historical_hashes()
    POOLS.mkdir(parents=True,exist_ok=True)
    for key,(seed,count,density) in SUITES.items():
        path=POOLS/f"{key}.npz"
        if key not in names and not path.exists():
            continue
        if not path.exists():
            rng=np.random.default_rng(np.random.SeedSequence([58014900,seed]))
            grids=[]
            while len(grids)<count:
                grid,_=make_map(rng,64,density)
                if grid is not None:
                    grids.append(grid)
            np.savez_compressed(path,maps=grids)
        maps=load_pool(path)
        ids=[digest(g) for g in maps]
        if len(set(ids))!=count or used.intersection(ids):
            raise ValueError(f"Invalid or repeated terrain in {key}")
        meta=dict(seed=seed,count=count,density=density,ids=ids,sha256=digest(maps))
        seal=path.with_suffix(".json")
        if seal.exists():
            if meta!=read(seal):
                raise ValueError(f"Terrain changed: {key}")
        else:
            save(seal,meta)
        used.update(ids)


def load(name):
    path=POOLS/f"{name}.npz"
    maps=load_pool(path)
    if digest(maps)!=read(path.with_suffix(".json"))["sha256"]:
        raise ValueError(f"Terrain hash mismatch: {name}")
    return maps


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites",choices=SUITES,nargs="+")
    prepare(parser.parse_args().suites)
