"""Generate PROPOSAL_STUDY_RESULT.md from results/proposal/study/result.json (no hand-typed numbers)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path("results/proposal/study")
UNITS = {"coverage_auc": "area pts", "coverage": "final cov. pts", "complete": "completion pts", "steps": "ticks",
         "poi_time": "ticks", "overlap": "overlap pts", "useful_send_fraction": "useful-send pts",
         "relay_cells": "cells", "sends": "sends"}


def verdict(r):
    if r.get("predicted_sign") is None:
        return ""
    return "held" if r["prediction_held"] else ("**contradicted**" if r["prediction_contradicted"] else "not shown")


def row(r):
    pred = {1: "+", -1: "−", None: ""}[r.get("predicted_sign")]
    ahead = f"{r['seeds_ahead']}/{r['seeds']}" if r.get("seeds_ahead") is not None else ""
    return (f"| {r['id']} | {r['first']} − {r['second']} | {r['metric']} | {r['difference']:+.2f} | "
            f"[{r['low95']:+.2f}, {r['high95']:+.2f}] | {ahead} | {pred} | {verdict(r)} |")


HEADER = ["| Contrast | Comparison | Metric | Difference | 95% interval | Seeds higher | Predicted | Result |",
          "|---|---|---|---|---|---|---|---|"]


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run_notes():
    """The one failed training run, read from its kept files."""
    stalled = BASE / "stalled" / "F-cnn-3106819"
    if not stalled.exists():
        return []
    val = read_rows(stalled / "run" / "validation.csv")
    trained = int(read_rows(stalled / "run" / "training.csv")[-1]["steps"])
    rerun = json.loads((BASE / "runs" / "F-cnn" / "3106819" / "complete.json").read_text())
    return ["## Run notes", "",
            f"- One training run failed and was rerun. `F-cnn` seed 3106819 stopped making progress at {trained:,} of "
            "8,388,608 steps. Its main thread waited on a CUDA stream that never completed while the GPU sat idle "
            "(`results/proposal/study/stalled/F-cnn-3106819/STALLED.md`). The process was stopped and the seed was "
            "rerun from the start, unchanged. The analysis uses the rerun.",
            f"- Best validation area: {100 * max(float(r['coverage_auc']) for r in val):.2f}% for the stalled attempt, "
            f"which was last validated at {int(val[-1]['steps']):,} steps, and {100 * rerun['validation_best']:.2f}% "
            "for the rerun.",
            "- While that seed retrained, the contrasts without `F-cnn` were computed once by a separate script that "
            "reuses the frozen analysis functions (`table`, `bootstrap`, `summarize`); the script and its output are "
            "in `results/proposal/study/interim/`. The analysis code, contrasts and data were not changed afterwards.",
            ""]


def audit_notes(res):
    """Caveats raised by the independent audit, with numbers read from result.json."""
    by_id = {r["id"]: r for r in res["contrasts"]}
    m = res["means"]
    gaps = [100 * (m[s]["F-full"]["coverage_auc"] - m[s]["F-shared"]["coverage_auc"])
            for s in ("team2", "std64", "team4", "team5")]
    return ["## Audit notes", "",
            "An independent audit recomputed every contrast, factorial effect, mean and validation curve from the "
            "episode files with its own code, checked the intervals with its own bootstrap, re-derived the maps, seeds "
            "and draws from the commit and the drand randomness, and checked every sidecar against the checkpoints "
            "and map files. Everything matched. Its scripts and outputs are in `results/proposal/study/audit/`. Its "
            "caveats:", "",
            f"- M1-overlap is labelled contradicted on a lower bound of {by_id['M1-overlap']['low95']:+.3f}, just above "
            "zero. Another bootstrap stream could label it not shown.",
            f"- M4-relay holds by construction: lander-only teams cannot relay "
            f"({m['std64']['F-lander']['relay_cells']:.0f} relay cells).",
            "- The listening contrasts compare the same five checkpoints in two settings but resample their seeds "
            "independently, which widens those intervals.",
            "- The proposal's prediction that the baseline degrades faster as rovers are added has no contrast of its "
            "own. Descriptively, `F-full` − `F-shared` area is " + ", ".join(f"{g:+.2f}" for g in gaps) +
            " with 2, 3, 4 and 5 rovers: the method falls further behind as rovers are added.", ""]


def markdown():
    res = json.loads((BASE / "result.json").read_text())
    der = json.loads((BASE / "derived.json").read_text())
    rows = res["contrasts"]
    by = lambda prefix: [r for r in rows if r["id"].startswith(prefix)]
    preds = [r for r in rows if r.get("predicted_sign") is not None]
    held = sum(bool(r["prediction_held"]) for r in preds)
    contra = sum(bool(r["prediction_contradicted"]) for r in preds)
    L = ["# Proposal-completion study: result", "",
         f"Protocol frozen in commit `{der['commit'][:10]}` ([PROPOSAL_STUDY_PROTOCOL.md](PROPOSAL_STUDY_PROTOCOL.md)). "
         f"Maps, seeds and draws were derived from that commit and drand round {der['beacon']['round']} "
         f"(`{der['beacon']['randomness'][:16]}…`). Generated by `python -m lunar.proposal_report` from "
         "`results/proposal/study/result.json`. Differences are first minus second; area, coverage, completion, "
         "overlap and useful-send are in percentage points, steps and POI time in ticks. Intervals are 95% crossed "
         "bootstrap over maps and seeds (5 seeds per learned arm).", "",
         f"**Proposal predictions:** {len(preds)} checked, {held} held, {contra} contradicted, "
         f"{len(preds) - held - contra} not shown. \"Seeds higher\" counts the first arm's seeds whose mean is above "
         "the second arm's mean; for steps, POI time and overlap, higher is worse.", "", *run_notes(),
         *audit_notes(res),
         "## 1. The research question at full size (64×64, 512 ticks, standard terrain)", "",
         "`F-full` is the proposal's method (per-rover difference credit + potential shaping). `F-shared` is the "
         "feedback's recommended main baseline (MAPPO on the full shared team reward), `F-flat` the proposal's "
         "original flat-reward baseline.", "", *HEADER]
    L += [row(r) for r in by("M1-") + by("M2-")]
    L += ["", "## 2. Full-size comparisons", "", *HEADER]
    L += [row(r) for r in rows if r["id"] in ("M3", "M4", "M4-relay", "M5", "M6", "M7", "M8", "M9")]
    L += ["", "## 3. Component comparisons on 32×32 (completion is measurable here)", "", *HEADER]
    L += [row(r) for r in rows if r["id"].startswith("S")]
    L += ["", "### The proposal's 2×2 factorial (difference credit × shaping, 32×32)", "",
          "| Metric | Effect | Estimate | 95% interval |", "|---|---|---|---|"]
    L += [f"| {f['metric']} | {f['effect']} | {f['difference']:+.2f} | [{f['low95']:+.2f}, {f['high95']:+.2f}] |"
          for f in res["factorial"]]
    L += ["", "## 4. Generalization (trained on 64×64 with 3 rovers and 15% hazards)", "", *HEADER]
    L += [row(r) for r in by("G-")]
    L += ["", "## 5. Listening effect (area lost when the learned team cannot use messages)", "", *HEADER]
    L += [row(r) for r in by("L-")]
    L += ["", "## 6. Means in every setting", ""]
    for setting, names in res["means"].items():
        L += [f"**{setting}**", "", "| Controller | Area % | Final coverage % | Completion % | Steps | POI time | "
              "Overlap % | Useful sends % | Seed SD of area |", "|---|---|---|---|---|---|---|---|---|"]
        for n, m in names.items():
            sd = f"{m['seed_sd_area']:.2f}" if "seed_sd_area" in m else ""
            L.append(f"| {n} | {100 * m['coverage_auc']:.2f} | {100 * m['coverage']:.2f} | {100 * m['complete']:.1f} | "
                     f"{m['steps']:.0f} | {m['poi_time']:.0f} | {100 * m['overlap']:.1f} | "
                     f"{100 * m['useful_send_fraction']:.1f} | {sd} |")
        L.append("")
    L += ["## 7. Validation learning curves (area %, mean ± SD across seeds, every 524,288 steps)", "",
          "| Arm | Curve |", "|---|---|"]
    for arm, c in res["validation_curves"].items():
        pts = ", ".join(f"{m:.1f}±{s:.1f}" for m, s in zip(c["mean"][::2], c["sd"][::2]))
        L.append(f"| {arm} | {pts} |")
    (Path("PROPOSAL_STUDY_RESULT.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote PROPOSAL_STUDY_RESULT.md: {len(preds)} predictions, {held} held, {contra} contradicted")


if __name__ == "__main__":
    markdown()
