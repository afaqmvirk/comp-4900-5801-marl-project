"""Independent helpers for the second-addendum audit. No imports from lunar.* here."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:/Users/afaqv/Carleton/COMP5801/lunar-fair-retest/research")
REPO = ROOT.parent
A2 = ROOT / "results/proposal/addendum2"
MAIN = ROOT / "results/proposal/study"
AUDIT = A2 / "audit"

PROTO = json.loads((A2 / "protocol.json").read_text(encoding="utf-8"))
DER = json.loads((A2 / "derived.json").read_text(encoding="utf-8"))
MAIN_DER = json.loads((MAIN / "derived.json").read_text(encoding="utf-8"))
RESULT = json.loads((A2 / "result.json").read_text(encoding="utf-8"))
HORIZON = json.loads((A2 / "horizon.json").read_text(encoding="utf-8"))
UNSCALED = {"steps", "poi_time", "relay_cells", "sends"}
FREEZE = "e42b5d9160dd3bab77926c84f6f6a86e8bfd83b0"
DERIVE = "2a57a269dd245e3e69a7bc145eda525da8ce6594"


def sha_raw(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_norm(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".cpp", ".hpp", ".json", ".md", ".csv", ".txt"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git(*args, text=True):
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=text, check=True).stdout
    return out.strip() if text else out


def scale(metric):
    return 1.0 if metric in UNSCALED else 100.0


def seeds_of(ref):
    if ref.startswith("main:"):
        return MAIN_DER["seeds"][ref[5:]]
    return DER["seeds"][ref]


def episode_files(setting, ref):
    if ref.startswith("hand:"):
        return [A2 / "episodes" / setting / f"hand-{ref[5:]}.csv"]
    if ref.startswith("main:"):
        return [MAIN / "episodes" / setting / f"{ref[5:]}-{s}.csv" for s in seeds_of(ref)]
    return [A2 / "episodes" / setting / f"{ref}-{s}.csv" for s in seeds_of(ref)]


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_map(path, metric):
    out = {}
    for r in read_rows(path):
        m = int(r["map"])
        if m in out:
            raise ValueError(f"duplicate map {m} in {path}")
        out[m] = float(r[metric])
    return out


def matrix(setting, ref, metric):
    """rows = seeds (1 for a hand rule), columns = map index 0..N-1 (checked complete)."""
    rows = [by_map(p, metric) for p in episode_files(setting, ref)]
    keys = sorted(rows[0])
    for r in rows:
        if sorted(r) != keys:
            raise ValueError(f"{ref}@{setting}: files cover different maps")
    if keys != list(range(len(keys))):
        raise ValueError(f"{ref}@{setting}: map ids are not 0..N-1")
    return np.array([[r[k] for k in keys] for r in rows])


class Log:
    """Print and keep lines; write them to a .txt beside the script."""

    def __init__(self, name):
        self.path = AUDIT / f"{name}.txt"
        self.lines = []
        self.problems = []

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.lines.append(line)

    def check(self, ok, label, detail=""):
        tag = "OK  " if ok else "FAIL"
        self(f"[{tag}] {label}" + (f" -- {detail}" if detail else ""))
        if not ok:
            self.problems.append(label)
        return ok

    def note(self, label):
        self(f"[NOTE] {label}")

    def save(self):
        self(f"\nPROBLEMS: {len(self.problems)}" + ("" if not self.problems else " -> " + "; ".join(self.problems)))
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
