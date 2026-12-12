"""Generate PROPOSAL_ADDENDUM2_RESULT.md from the files in results/proposal/addendum2.

Numbers come from result.json, horizon.json, derived.json, the runs and the episode files. The audit section quotes
the independent audit's outputs in results/proposal/addendum2/audit/.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

BASE = Path("results/proposal/addendum2")
LEARNED = ("H-full", "H-shared")


def num(x):
    """Signed with two decimals, or three when two would round a nonzero value to zero."""
    if x == 0:
        return "0.00"
    s = f"{x:+.2f}"
    return f"{x:+.3f}" if s in ("+0.00", "-0.00") else s


def verdict(r):
    if r.get("predicted_sign") is None:
        return ""
    return "held" if r["prediction_held"] else ("**contradicted**" if r["prediction_contradicted"] else "not shown")


def row(r):
    pred = {1: "+", -1: "−", None: ""}[r.get("predicted_sign")]
    higher = f"{r['seeds_higher']}/{r['seeds']}" if r.get("seeds_higher") is not None else ""
    return (f"| {r['id']} | {r['first']} − {r['second']} | {r['metric']} | {num(r['difference'])} | "
            f"[{num(r['low95'])}, {num(r['high95'])}] | {higher} | {pred} | {verdict(r)} |")


HEADER = ["| Contrast | Comparison | Metric | Difference | 95% interval | Seeds higher | Predicted | Result |",
          "|---|---|---|---|---|---|---|---|"]


def episodes(setting, name):
    with (BASE / "episodes" / setting / f"{name}.csv").open(newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def finish_ticks(rows):
    return [r["steps"] for r in rows if r["complete"] >= 1]


def long_missions(der):
    learned = {arm: [r for s in der["seeds"][arm] for r in episodes("std64long", f"{arm}-{s}")] for arm in LEARNED}
    hands = {h: episodes("std64long", f"hand-{h}") for h in ("best64", "relay64")}
    return learned, hands


def validation_finishes(der, val_maps):
    out = []
    for arm, seeds in der["seeds"].items():
        for s in seeds:
            with (BASE / "runs" / arm / str(s) / "validation.csv").open(newline="") as f:
                out += [f"{arm} seed {s}, {round(float(r['complete']) * val_maps)} of {val_maps} maps at step "
                        f"{int(float(r['steps'])):,}" for r in csv.DictReader(f) if float(r["complete"]) > 0]
    return out


def notes(der, res, hz):
    """Facts about the runs and the long missions, read from the run and episode files."""
    done = [json.loads(p.read_text()) for p in sorted(BASE.glob("runs/*/*/complete.json"))]
    expected = sum(len(s) for s in der["seeds"].values())
    minutes = [d["training_seconds"] / 60 for d in done]
    steps = sorted({d["joint_steps"] for d in done})
    out = [f"- **Runs.** {len(done)} of {expected} runs finished, each after {', '.join(f'{s:,}' for s in steps)} steps, "
           f"in one launch with no crash, stall or rerun ({min(minutes):.0f}–{max(minutes):.0f} minutes each, all in "
           "parallel on the CPU). For 65 seconds during training (01:20:35–01:21:40 UTC), another session working on "
           "the film switched this checkout to the commit before the freeze, which took the frozen study files off "
           "disk. The running trainers do not read them, and the audit reproduced every kept checkpoint's validation "
           "scores and every test episode bit for bit. Scoring and this analysis ran once, after every run had finished; "
           "there was no interim look."]
    H = res["long_horizon"]
    learned, hands = long_missions(der)
    parts = [f"{arm} {len(finish_ticks(rows))} of {len(rows)} (final coverage "
             f"{100 * sum(r['coverage'] for r in rows) / len(rows):.1f}% on average, best mission "
             f"{100 * max(r['coverage'] for r in rows):.2f}%)" for arm, rows in learned.items()]
    names = {"best64": "the best hand rule", "relay64": "the relay strategy"}
    parts_h = [f"{names[h]} {len(finish_ticks(rows))} of {len(rows)}" for h, rows in hands.items()]
    val_maps = next(iter(hz["results"].values()))["best64"]["maps"]
    vf = validation_finishes(der, val_maps)
    during = ("Learned teams never finished a validation map during training either." if not vf else
              f"During training, a learned team finished a validation map only once ({vf[0]})." if len(vf) == 1 else
              f"During training, learned teams finished validation maps in {len(vf)} validation rounds ({'; '.join(vf)}).")
    out.append(f"- **No learned team finished any of the 256 test maps at {H} ticks.** Missions finished: "
               f"{'; '.join(parts)}; {' and '.join(parts_h)}. {during}")
    return out


def long_note(der, res):
    """What the finishing and tick contrasts can and cannot say, from the episode files."""
    H = res["long_horizon"]
    learned, hands = long_missions(der)
    if any(r["steps"] != H for rows in learned.values() for r in rows):
        return []
    lr_steps = next(r for r in res["contrasts"] if r["id"] == "LR-steps")
    relay, best = finish_ticks(hands["relay64"]), finish_ticks(hands["best64"])
    mean_best = res["means"]["std64long"]["hand:best64"]["steps"]
    return [f"Every learned mission runs to the {H}-tick cap. So LR-steps ({num(lr_steps['difference'])}) only "
            f"restates LR-complete: the relay strategy finished {len(relay)} maps, at ticks "
            f"{min(relay):.0f}–{max(relay):.0f}. LB-steps, LS-steps and the best hand rule's {mean_best:.0f} mean "
            f"ticks reflect its finishing rate and its deadline-paced finishing tick (median "
            f"{statistics.median(best):g} on the {len(best)} maps it finished), not speed. Both hand rules were tuned "
            "for 512-tick missions.", ""]


AUDIT = ["## 5. Audit", "",
         "An independent audit's scripts and outputs are in `results/proposal/addendum2/audit/`. It re-derived every "
         "seed from the freezing commit and the drand round (fetched from two relays), checked every run's arguments "
         "and every test file's stamp, reproduced every checkpoint's validation rows, re-simulated all 22 test files "
         "bit for bit, recomputed every contrast with its own crossed bootstrap (identical intervals with the frozen "
         "seed) and found no map shared between the test, training and validation pools. Leaving out any one seed "
         "never changes the label of LT-coverage_auc or LM-coverage_auc, and in both every per-rover-credit seed is "
         "below every shared-score seed. The least stable labels are LM-overlap, LM-useful_send_fraction and "
         "LT-useful_send_fraction.", "",
         "**Why no learned team finishes** (diagnostic, not pre-registered; `audit/check6_diagnostic.txt`):", "",
         "- About 95% of the target cells a learned team misses at 1,024 ticks were never seen by any rover (94.6% "
         "for H-full, 95.3% for H-shared). Cells seen but not delivered are 0.20% and 0.12% of all targets.",
         "- They could have been seen: on 12 traced maps every missed cell is visible from some reachable position, "
         "and the best hand rule saw all of them.",
         "- On those maps the missed cells lie far from the lander (median distance 70–71, against 46 for all "
         "targets) and often on the map's edge (22–24%, against 6%).",
         "- The learned teams are still finding new cells at the deadline (the last new cell at a median tick of "
         "979–1,006 on the traced maps), while the best hand rule has seen everything by about tick 750 and spends "
         "the rest delivering.", ""]


def markdown():
    res = json.loads((BASE / "result.json").read_text())
    der = json.loads((BASE / "derived.json").read_text())
    hz = json.loads((BASE / "horizon.json").read_text())
    rows = res["contrasts"]
    preds = [r for r in rows if r.get("predicted_sign") is not None]
    held = sum(bool(r["prediction_held"]) for r in preds)
    contra = sum(bool(r["prediction_contradicted"]) for r in preds)
    by = lambda prefix: [r for r in rows if r["id"].startswith(prefix)]
    H = res["long_horizon"]
    learned, hands = long_missions(der)
    pairs = ""
    if not any(finish_ticks(r) for r in learned.values()):
        pairs = (" Two pairs are not independent: LM-complete and LM-steps are both exactly zero because no learned "
                 "team finished a test map, and LR-complete and LR-steps both restate that the relay strategy "
                 f"finished {len(finish_ticks(hands['relay64']))} maps and the learned teams none.")
    L = ["# Proposal-study second addendum: result", "",
         f"Protocol frozen in commit `{der['commit'][:10]}` ([PROPOSAL_ADDENDUM2_PROTOCOL.md](PROPOSAL_ADDENDUM2_PROTOCOL.md)). "
         f"Seeds were derived from that commit and drand round {der['beacon']['round']} (`{der['beacon']['randomness'][:16]}…`). "
         "Arms were scored on the main study's 256 std64 test maps with its action draw. Generated by "
         "`python -m lunar.addendum2_report` from `results/proposal/addendum2/`: `result.json` for the contrasts, "
         "means and curves; `horizon.json`, `derived.json`, the runs' `complete.json` and `validation.csv` files and "
         "the episode CSVs for the notes and the mission-length table. Section 5 quotes the audit's outputs. "
         "Differences are first minus second, in percentage points (ticks for steps and POI time); intervals are 95% "
         "crossed bootstrap over maps and seeds. \"Seeds higher\" counts the first arm's seeds whose mean is above the "
         "second's (ties count as not higher); for steps, POI time and overlap, higher is worse. Seed SDs are "
         "population SDs over the 5 seeds.", "",
         f"**Proposal predictions:** {len(preds)} checked, {held} held, {contra} contradicted, "
         f"{len(preds) - held - contra} not shown.{pairs}", "",
         "## Notes", "", *notes(der, res, hz), "",
         "## Mission length", "",
         f"Chosen before the freeze on the 48 validation maps: the shortest candidate at which the best hand rule finishes "
         f"at least 90% of them, **{H} ticks**.", "",
         "| Length | Best hand rule finished | Relay strategy finished |", "|---|---|---|"]

    def cell(result):
        median = result["median_finish"]
        return f"{result['finished']}/{result['maps']}" + ("" if median is None else f" (median tick {median:g})")
    for probe, r in hz["results"].items():
        L.append(f"| {probe} | {cell(r['best64'])} | {cell(r['relay64'])} |")
    L += ["", "The frozen module's opening docstring still describes an earlier rule (the best hand rule's "
          "90th-percentile finishing tick, rounded up to a multiple of 512). It was dropped before the freeze because "
          "that rule's finishing tick follows the deadline; `measure_horizon` and the protocol use the rule above.", "",
          "## 1. Three times the training (512-tick missions)", "", *HEADER, *[row(r) for r in by("LT-")], "",
          f"## 2. Missions long enough for the best hand rule to finish ({H} ticks)", "", *HEADER,
          *[row(r) for r in by("LM-") + by("LR-") + by("LB-") + by("LS-")], "", *long_note(der, res), "## 3. Means", ""]
    for setting, names in res["means"].items():
        L += [f"**{setting}**", "", "| Controller | Area % | Final coverage % | Finished % | Ticks | POI time | Overlap % | "
              "Useful sends % | Seed SD of area |", "|---|---|---|---|---|---|---|---|---|"]
        for n, m in names.items():
            sd = f"{m['seed_sd_area']:.2f}" if "seed_sd_area" in m else ""
            L.append(f"| {n} | {100 * m['coverage_auc']:.2f} | {100 * m['coverage']:.2f} | {100 * m['complete']:.1f} | "
                     f"{m['steps']:.0f} | {m['poi_time']:.0f} | {100 * m['overlap']:.1f} | {100 * m['useful_send_fraction']:.1f} | {sd} |")
        L.append("")
    L += ["## 4. Validation learning curves (area %, mean ± population SD over the 5 seeds, from step 0 every "
          "2,097,152 steps)", "", "Values as stored in result.json (two decimals).", "", "| Arm | Curve |", "|---|---|"]
    for arm, c in res["validation_curves"].items():
        L.append(f"| {arm} | {', '.join(f'{m:.2f}±{s:.2f}' for m, s in zip(c['mean'][::2], c['sd'][::2]))} |")
    L += ["", *AUDIT]
    Path("PROPOSAL_ADDENDUM2_RESULT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote PROPOSAL_ADDENDUM2_RESULT.md: {len(preds)} predictions, {held} held, {contra} contradicted")


if __name__ == "__main__":
    markdown()
