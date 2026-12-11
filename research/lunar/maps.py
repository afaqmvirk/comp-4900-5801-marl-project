"""Generate frozen, disjoint lunar terrain suites and audit the construction cost."""

import argparse
from collections import deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np


@lru_cache(maxsize=None)
def smoothing(side, sigma):
    y = np.fft.fftfreq(side)[:, None]
    x = np.fft.rfftfreq(side)[None, :]
    return np.exp(-2 * np.pi**2 * sigma**2 * (x*x + y*y))


def field(rng, side, sigma):
    # The crop removes the cyclic seam of the FFT-filtered noise.
    size = side + 12
    noise = rng.normal(size=(size, size))
    smooth = np.fft.irfft2(np.fft.rfft2(noise) * smoothing(size, sigma), s=noise.shape)
    return smooth[6:-6, 6:-6]


def reachable(grid, start):
    height, width = grid.shape
    visited = np.zeros((height + 2, width + 2), dtype=bool)
    visited[1:-1, 1:-1] = (grid != 1) & (grid != 3)
    available = visited.ravel()
    stride = width + 2
    source = (start[0] + 1) * stride + start[1] + 1
    if not available[source]:
        raise ValueError("start cell must be walkable")
    available[source] = False
    frontier = deque([source])
    while frontier:
        p = frontier.popleft()
        for q in (p - stride, p - 1, p + 1, p + stride):
            if available[q]:
                available[q] = False
                frontier.append(q)
    return ((grid != 1) & (grid != 3)) & ~visited[1:-1, 1:-1]


def make_map(rng, side, density):
    # Rank a correlated field to create contiguous walls and crater-like clumps.
    grid = np.zeros((side, side), dtype=np.uint8)
    y, x = map(int, rng.integers(2, side - 2, size=2))
    hazard = field(rng, side, 1.1) + 0.55 * field(rng, side, 2.6)
    hazard[y-1:y+2, x-1:x+2] = -np.inf
    count = round(density * grid.size)
    if count:
        grid.flat[np.argpartition(hazard.ravel(), -count)[-count:]] = 1
    grid[y, x] = 3
    walkable = reachable(grid, (y - 1, x))
    pockets = (grid == 0) & ~walkable
    repaired = int(pockets.sum())
    if repaired > max(2, round(.015 * grid.size)):
        return None, repaired
    grid[pockets] = 1
    poi = field(rng, side, 1.0)
    poi[~walkable] = -np.inf
    poi[y-1:y+2, x-1:x+2] = -np.inf
    count = round(.05 * grid.size)
    grid.flat[np.argpartition(poi.ravel(), -count)[-count:]] = 2
    return grid, repaired


# Split numbers are permanent. Adding a suite does not change an existing one.
SUITES = {
    "train": (11, 16, .15, 1024), "val": (12, 16, .15, 48),
    "test": (13, 16, .15, 100), "size24": (14, 24, .15, 100),
    "dense": (15, 16, .25, 100), "sparse": (16, 16, .08, 100),
    "size64": (17, 64, .15, 100), "small": (18, 12, .15, 100),
    "train64": (19, 64, .15, 1024), "val64": (20, 64, .15, 48),
}


def load_pool(path):
    with np.load(path, allow_pickle=False) as archive:
        return archive["maps"]


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def generate(out, names):
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        split, side, density, size = SUITES[name]
        rng = np.random.default_rng(np.random.SeedSequence([58014900, split]))
        maps, rejects, repaired = [], 0, 0
        started = time.perf_counter()
        while len(maps) < size:
            grid, patch = make_map(rng, side, density)
            if grid is None:
                rejects += 1
                continue
            maps.append(grid)
            repaired += patch
        array = np.stack(maps)
        np.savez_compressed(out / f"{name}.npz", maps=array)
        manifest[name] = {"shape": list(array.shape), "density_requested": density,
                          "density_realized": float((array == 1).mean()),
                          "rejected": rejects, "filled_unreachable": repaired,
                          "generation_seconds": round(time.perf_counter()-started, 4),
                          "seed_entropy": [58014900, split], "sha256_raw": digest(array)}
        print(name, manifest[name], flush=True)
    all_ids = set()
    for name, meta in manifest.items():
        array = load_pool(out / f"{name}.npz")
        if digest(array) != meta["sha256_raw"]:
            raise ValueError(f"{name} pool has changed")
        ids = {digest(grid) for grid in array}
        if len(ids) != len(array) or all_ids.intersection(ids):
            raise ValueError(f"duplicate map in split {name}")
        all_ids.update(ids)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    args = parser.parse_args()
    generate(args.out, args.suites)
