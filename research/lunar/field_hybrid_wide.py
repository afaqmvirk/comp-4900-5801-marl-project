"""Calibrate the frozen field switch over lower thresholds on the same development terrain."""
import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path

from . import field_hybrid as original
from . import ship_dense_hand as dense
from . import slot_hand


OUT = Path("results/ship/field_hybrid_wide")
TICKS = (16, 32, 64, 96, 128)
CUTOFFS = (.08, .10, .12, .14, .15, .16, .17)
REFERENCE = "previous_gate"
METRICS = (*dense.METRICS, "density")


def options():
    selected = json.loads((original.OUT / "selected.json").read_text())
    candidates = {f"t{t}_p{round(c*100)}": (t, c) for t, c in product(TICKS, CUTOFFS)}
    return {**candidates, **original.CONTROLS, REFERENCE: tuple(selected["settings"])}


def _issues(row, role):
    issues = []
    if row["hand_fraction_2"] < .25:
        issues.append("under_25_percent_dense_activation")
    if row["hand_fraction_1"] > .35:
        issues.append("over_35_percent_nominal_activation")
    if row["objective_1"] < role["objective_1"] - .005:
        issues.append("nominal_loss_over_half_point")
    return issues


def _select(stages):
    dev = {r["candidate"]: r for r in stages["development"]}
    scr = {r["candidate"]: r for r in stages["screen"]}
    candidates = [k for k in options() if k not in {REFERENCE, *original.CONTROLS}]
    ledger = {}
    for k in candidates:
        ledger[k] = {s: _issues(scores[k], scores["role"])
                     for s, scores in (("screen", scr), ("development", dev))}
    eligible = [k for k in candidates if not any(ledger[k].values())]
    # In the absence of a qualifying gate retain the previous independently
    # frozen selector, whose pure-control comparisons are available in this panel.
    chosen = min(eligible, key=lambda k: (-dev[k]["objective"], k)) if eligible else REFERENCE
    return chosen, ledger


def load_motor(name="selected"):
    if name in original.CONTROLS or name == REFERENCE:
        return original.load_motor("selected" if name == REFERENCE else name)
    if name != "selected":
        raise ValueError(f"Unknown wide field hybrid {name!r}")
    path = OUT / "selected.json"
    if slot_hand._hash(path) != (OUT / "selected.sha256").read_text().strip():
        raise ValueError("Wide field hybrid selection seal differs")
    return original.Motor(*json.loads(path.read_text())["settings"])


def tune(workers):
    if (OUT / "selected.sha256").exists():
        raise FileExistsError("The wide field hybrid is already sealed")
    original.verify()
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = options()
    protocol = dict(candidates=candidates, draws=dense.DRAW, radio="h252", cohorts=dense.COHORTS,
                    previous_selection="e3612d3405d34774bfacb90c9fbf1408f7d1dccfb87a190f25cfe459849b7cff",
                    entry="Keep settings with at least 25% dense rover switches, at most 35% nominal switches, and nominal joint at most 0.005 below the role navigator, independently on both calibration samples.",
                    ranking="Maximize the equally weighted mixed development joint endpoint among eligible candidates. Lexicographic label breaks ties. If none qualify keep the original e361 field selector.",
                    provenance="The wider search was requested after observing the original selector's low dense activation on these same development grids. These samples are for calibration.")
    slot_hand._write(OUT / "protocol.json", protocol)
    stages = {}
    for split in ("screen", "development"):
        rows = original._panel(split, candidates, workers)
        stages[split] = original._scores(rows)
        slot_hand._csv(OUT / f"{split}_episodes.csv", rows)
        slot_hand._csv(OUT / f"{split}_scores.csv", stages[split])
        print(f"{split}: {len(rows)} episodes", flush=True)
    selected, ledger = _select(stages)
    slot_hand._write(OUT / "eligibility.json", ledger)
    evidence = [Path("lunar/field_hybrid_wide.py"), Path("lunar/field_hybrid.py"),
                original.OUT / "selected.json", original.OUT / "selected.sha256",
                dense.ROOT / "screen.npz", dense.ROOT / "development.npz",
                *(OUT / f for f in ("protocol.json", "eligibility.json", "screen_episodes.csv",
                                     "screen_scores.csv", "development_episodes.csv", "development_scores.csv"))]
    record = dict(name=selected, settings=candidates[selected],
                  eligible=[k for k, issues in ledger.items() if not any(issues.values())],
                  scores={s: {r["candidate"]: r for r in scores if r["candidate"]
                           in {selected, REFERENCE, *original.CONTROLS}} for s, scores in stages.items()},
                  sha256={p.as_posix(): original._file_hash(p) for p in evidence})
    slot_hand._write(OUT / "selected.json", record)
    (OUT / "selected.sha256").write_bytes((slot_hand._hash(OUT / "selected.json") + "\n").encode())
    return selected


def verify():
    original.verify()
    record = json.loads((OUT / "selected.json").read_text())
    load_motor()
    for name, wanted in record["sha256"].items():
        if original._file_hash(Path(name)) != wanted:
            raise ValueError(f"Wide calibration evidence differs: {name}")
    stages = {}
    candidates = options()
    for split in ("screen", "development"):
        with (OUT / f"{split}_episodes.csv").open(newline="") as stream:
            rows = [dict(r, **{k: float(r[k]) for k in METRICS},
                         map=int(r["map"]), hand_rovers=int(r["hand_rovers"])) for r in csv.DictReader(stream)]
        ids = json.loads((dense.ROOT / f"{split}.json").read_text())["ids"]
        if {r["candidate"] for r in rows} != set(candidates):
            raise ValueError("Wrong wide selector roster")
        for key in candidates:
            sub = [r for r in rows if r["candidate"] == key]
            if [(r["map"], r["map_hash"]) for r in sub] != list(enumerate(ids)):
                raise ValueError("Unpaired wide selector panel")
        stages[split] = original._scores(rows)
    winner, ledger = _select(stages)
    if (winner != record["name"] or list(candidates[winner]) != record["settings"]
            or ledger != json.loads((OUT / "eligibility.json").read_text())):
        raise ValueError("Wide selector calibration ranking differs")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "verify"))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    print(tune(args.workers) if args.action == "tune" else verify())
