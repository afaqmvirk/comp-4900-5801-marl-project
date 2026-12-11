"""Independent loaders for the proposal-study audit (no imports from lunar.*)."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

R = Path(r"C:/Users/afaqv/Carleton/COMP5801/lunar-fair-retest/research")
S = R / "results" / "proposal" / "study"
P = json.loads((S / "protocol.json").read_text(encoding="utf-8"))
D = json.loads((S / "derived.json").read_text(encoding="utf-8"))
RES = json.loads((S / "result.json").read_text(encoding="utf-8"))
SCALE1 = {"steps", "poi_time", "relay_cells", "sends"}

_cache = {}


def scale(metric):
    return 1.0 if metric in SCALE1 else 100.0


def rows(setting, name):
    key = (setting, name)
    if key not in _cache:
        with (S / "episodes" / setting / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            _cache[key] = list(csv.DictReader(f))
    return _cache[key]


def column(setting, name, metric):
    return np.array([float(r[metric]) for r in rows(setting, name)], dtype=float)


def resolve(ref, setting):
    """-> (setting, [episode names], learned?)"""
    if "@" in ref:
        ref, setting = ref.split("@", 1)
    if ref.startswith("hand:"):
        return setting, [f"hand-{ref[5:]}"], False
    return setting, [f"{ref}-{s}" for s in D["seeds"][ref]], True


def matrix(ref, setting, metric):
    st, names, learned = resolve(ref, setting)
    return np.stack([column(st, n, metric) for n in names]), learned


def pair(ct):
    a, la = matrix(ct["first"], ct["setting"], ct["metric"])
    b, lb = matrix(ct["second"], ct["setting"], ct["metric"])
    n = min(a.shape[1], b.shape[1])
    return a[:, :n], b[:, :n], la, lb


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_norm(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".cpp", ".hpp", ".json", ".md", ".csv", ".txt"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


FACT_FNS = {"difference main effect": lambda f, d, s, h: ((f + d) - (s + h)) / 2,
            "shaping main effect": lambda f, d, s, h: ((f + s) - (d + h)) / 2,
            "interaction": lambda f, d, s, h: (f - d) - (s - h)}
