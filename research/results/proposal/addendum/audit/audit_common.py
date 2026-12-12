"""Independent audit helpers (no imports from lunar.*)."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/afaqv/Carleton/COMP5801/lunar-fair-retest/research")
ADD = ROOT / "results/proposal/addendum"
MAIN = ROOT / "results/proposal/study"

PROTO = json.loads((ADD / "protocol.json").read_text())
DER = json.loads((ADD / "derived.json").read_text())
MAIN_DER = json.loads((MAIN / "derived.json").read_text())
RESULT = json.loads((ADD / "result.json").read_text())
UNSCALED = {"steps", "poi_time", "relay_cells", "sends"}


def sha_raw(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def seeds_of(ref):
    if ref.startswith("main:"):
        return MAIN_DER["seeds"][ref[5:]]
    return DER["seeds"][ref]


def episode_file(setting, ref, seed):
    if ref.startswith("main:"):
        return MAIN / "episodes" / setting / f"{ref[5:]}-{seed}.csv"
    return ADD / "episodes" / setting / f"{ref}-{seed}.csv"


def read_by_map(path, metric):
    """Return {map_index: value}; refuse duplicates."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m = int(r["map"])
            if m in out:
                raise ValueError(f"duplicate map {m} in {path}")
            out[m] = float(r[metric])
    return out


def matrix(setting, ref, metric, maps=None):
    """seeds x maps array, columns ordered by map index (intersection if maps given)."""
    rows = [read_by_map(episode_file(setting, ref, s), metric) for s in seeds_of(ref)]
    keys = sorted(set.intersection(*[set(r) for r in rows]))
    if any(set(r) != set(keys) for r in rows):
        raise ValueError(f"seed files for {ref}@{setting} cover different maps")
    if maps is not None:
        keys = [k for k in maps]
    return np.array([[r[k] for k in keys] for r in rows]), keys


def paired(specs, metric):
    """specs: list of (setting, ref). Return arrays paired on common map indices."""
    mats = [matrix(s, ref, metric) for s, ref in specs]
    common = sorted(set.intersection(*[set(k) for _, k in mats]))
    out = []
    for (m, keys) in mats:
        idx = [keys.index(c) for c in common]
        out.append(m[:, idx])
    return out, common


def crossed_bootstrap(arrays, weights, B, rng):
    """Maps resampled jointly for all arrays; seeds resampled independently per array.
    Mean of resampled seeds x maps block computed from multinomial counts."""
    M = arrays[0].shape[1]
    assert all(a.shape[1] == M for a in arrays)
    map_idx = rng.integers(0, M, size=(B, M))
    C = np.zeros((B, M))
    np.add.at(C, (np.repeat(np.arange(B), M), map_idx.ravel()), 1.0)
    stat = np.zeros(B)
    for a, w in zip(arrays, weights):
        S = a.shape[0]
        sidx = rng.integers(0, S, size=(B, S))
        D = np.zeros((B, S))
        np.add.at(D, (np.repeat(np.arange(B), S), sidx.ravel()), 1.0)
        per_seed = C @ a.T  # B x S: sum over resampled maps for each original seed
        stat += w * (D * per_seed).sum(1) / (S * M)
    return stat
