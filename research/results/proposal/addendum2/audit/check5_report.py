"""Check 5: PROPOSAL_ADDENDUM2_RESULT.md against result.json and the raw files.

(a) re-run the generator's own code in memory (paths patched, nothing written) and diff against the .md;
(b) parse every table in the .md and compare each cell with values recomputed here from the CSVs / run files;
(c) check each factual sentence the generator hard-codes.
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A2, DER, HORIZON, PROTO, RESULT, ROOT, Log, matrix, scale  # noqa: E402

log = Log("check5_report")
os.chdir(ROOT)
md = (ROOT / "PROPOSAL_ADDENDUM2_RESULT.md").read_text(encoding="utf-8")

# (a) regenerate ------------------------------------------------------------------------------------------------------
src = (ROOT / "lunar/addendum2_report.py").read_text(encoding="utf-8")
cap = []


class _Sink:
    def write_text(self, text, encoding=None):
        cap.append(text)


src = src.replace('Path("PROPOSAL_ADDENDUM2_RESULT.md")', "_Sink()")
ns = {"__name__": "audit_regen", "_Sink": _Sink}
exec(compile(src, "addendum2_report(patched)", "exec"), ns)
ns["markdown"]()
log.check(cap and cap[0] == md, "the .md is exactly what the generator produces from the current files (no hand edits)")

# (b) tables -----------------------------------------------------------------------------------------------------------
lines = md.splitlines()


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


res = {r["id"]: r for r in RESULT["contrasts"]}
seen_ids = []
for line in lines:
    if not re.match(r"^\| (LT|LM|LR|LB|LS)-", line):
        continue
    cid, comp, metric, diff, interval, higher, pred, verdict = cells(line)
    seen_ids.append(cid)
    c = next(x for x in PROTO["contrasts"] if x["id"] == cid)
    a, b = matrix(c["setting"], c["first"], c["metric"]), matrix(c["setting"], c["second"], c["metric"])
    k = scale(c["metric"])
    r = res[cid]
    want_higher = f"{int((a.mean(1) > b.mean()).sum())}/{a.shape[0]}" if a.shape[0] > 1 else ""
    want_pred = {1: "+", -1: "−", None: ""}[c["predicted_sign"]]
    want_verdict = "" if c["predicted_sign"] is None else (
        "held" if r["prediction_held"] else "**contradicted**" if r["prediction_contradicted"] else "not shown")
    ok = (comp == f"{c['first']} − {c['second']}" and metric == c["metric"] and diff == f"{k * (a.mean() - b.mean()):+.2f}"
          and interval == f"[{r['low95']:+.2f}, {r['high95']:+.2f}]" and higher == want_higher and pred == want_pred
          and verdict == want_verdict)
    log.check(ok, f"table row {cid}: {diff} {interval} {higher} {pred} {verdict or '(descriptive)'}")
log.check(sorted(seen_ids) == sorted(res), f"all {len(res)} contrasts appear once in the .md tables")

setting = None
names_seen = []
for line in lines:
    if line.startswith("**std64"):
        setting = line.strip("*")
        continue
    if setting and line.startswith("| ") and not line.startswith("| Controller") and not line.startswith("|---"):
        row = cells(line)
        if len(row) != 9:
            setting = None
            continue
        name = row[0]
        names_seen.append((setting, name))
        f = {m: matrix(setting, name, m) for m in ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap",
                                                   "useful_send_fraction")}
        want = [name, f"{100 * f['coverage_auc'].mean():.2f}", f"{100 * f['coverage'].mean():.2f}",
                f"{100 * f['complete'].mean():.1f}", f"{f['steps'].mean():.0f}", f"{f['poi_time'].mean():.0f}",
                f"{100 * f['overlap'].mean():.1f}", f"{100 * f['useful_send_fraction'].mean():.1f}",
                "" if name.startswith("hand:") else f"{100 * f['coverage_auc'].mean(1).std():.2f}"]
        log.check(row == want, f"means row {setting}/{name}: {' | '.join(row[1:])}", f"want {' | '.join(want[1:])}")
    elif line.startswith("## 4"):
        setting = None
log.check(len(names_seen) == 8, f"means tables have {len(names_seen)} rows")

section4 = lines[next(i for i, x in enumerate(lines) if x.startswith("## 4")):]
for line in section4:
    m = re.match(r"^\| ((?:L|H)-(?:full|shared)) \| (.+) \|$", line)
    if not m:
        continue
    arm, curve = m.group(1), m.group(2)
    v = []
    for seed in DER["seeds"][arm]:
        with (A2 / "runs" / arm / str(seed) / "validation.csv").open(newline="") as fh:
            v.append([float(r["coverage_auc"]) for r in csv.DictReader(fh)])
    arr = 100 * np.array(v)
    mean, sd = arr.mean(0).round(2), arr.std(0).round(2)
    want = ", ".join(f"{mu:.2f}±{s:.2f}" for mu, s in zip(mean[::2], sd[::2]))
    log.check(curve == want, f"validation curve {arm}: 13 points at 0, 2,097,152, ..., 25,165,824 steps match "
                             "validation.csv (SD is ddof=0)")
for probe, r in HORIZON["results"].items():
    def cell(x):
        return f"{x['finished']}/{x['maps']}" + ("" if x["median_finish"] is None else f" (median tick {x['median_finish']:.0f})")
    log.check(f"| {probe} | {cell(r['best64'])} | {cell(r['relay64'])} |" in lines, f"mission-length row {probe}")
halves = {p: [n for n, x in r.items() if x["median_finish"] is not None and x["median_finish"] % 1]
          for p, r in HORIZON["results"].items()}
log.note(f"median ticks ending in .5 are rounded half-to-even by Python's format (e.g. 1495.5 -> 1496, 3032.5 -> 3032): {halves}")

# (c) sentences ---------------------------------------------------------------------------------------------------------
preds = [r for r in RESULT["contrasts"] if r["predicted_sign"] is not None]
log.check("**Proposal predictions:** 15 checked, 2 held, 9 contradicted, 4 not shown." in md, "prediction tally sentence")
log.check(f"commit `{DER['commit'][:10]}`" in md and f"drand round {DER['beacon']['round']} (`{DER['beacon']['randomness'][:16]}…`)" in md,
          "freeze commit and beacon in the header")
done = [json.loads(p.read_text()) for p in sorted(A2.glob("runs/*/*/complete.json"))]
mins = [d["training_seconds"] / 60 for d in done]
log.check(f"- **Runs.** 20 of 20 runs finished, each after 25,165,824 steps" in md and
          f"({min(mins):.0f}–{max(mins):.0f} minutes each" in md and len(done) == 20, "Runs note: counts, steps, minutes")
notes = []
for arm in ("H-full", "H-shared"):
    cov, comp = matrix("std64long", arm, "coverage"), matrix("std64long", arm, "complete")
    notes.append(f"{arm} {comp.sum():.0f} of {comp.size} (final coverage {100 * cov.mean():.1f}% on average, best mission "
                 f"{100 * cov.max():.2f}%)")
    log(f"  {arm}: per-seed mean final coverage {np.round(100 * cov.mean(1), 2).tolist()}; worst mission "
        f"{100 * cov.min():.2f}%; maps >= 99% coverage: {int((cov >= .99).sum())} of {cov.size}")
best = matrix("std64long", "hand:best64", "complete")
relay = matrix("std64long", "hand:relay64", "complete")
expect = (f"Missions finished: {notes[0]}; {notes[1]}; the best hand rule {best.sum():.0f} of {best.size} and the relay "
          f"strategy {relay.sum():.0f} of {relay.size}.")
log.check(expect in md, "long-mission note numbers (finished, average and best final coverage, hand rules)", expect)
lm = [res["LM-complete"], res["LM-steps"]]
log.check(all(r["difference"] == r["low95"] == r["high95"] == 0 for r in lm),
          "LM-complete and LM-steps are exactly zero with zero-width intervals")
log.note(f"LS-coverage_auc interval prints as [-0.00, +0.87]; the stored lower bound is "
         f"{res['LS-coverage_auc']['low95']:.4f} (descriptive contrast, no label)")
# steps of the best hand rule track the deadline (protocol's own caveat)
st = matrix("std64long", "hand:best64", "steps")[0]
fin = best[0] == 1
log.note(f"best64 finishing ticks on test maps: median {np.median(st[fin]):.0f}, 10-90% {np.percentile(st[fin], 10):.0f}-"
         f"{np.percentile(st[fin], 90):.0f} of a 1024 deadline; the protocol says its finishing tick 'says nothing about "
         "speed', but the report's LB-/LS-steps rows and the 933-tick mean carry no such caveat")
rst = matrix("std64long", "hand:relay64", "steps")[0]
log.note(f"relay64 finished maps {np.flatnonzero(relay[0] == 1).tolist()} at ticks {rst[relay[0] == 1].astype(int).tolist()}: "
         f"LR-steps (+{res['LR-steps']['difference']:.2f}) is only those 7 maps' unused ticks, i.e. LR-complete restated")
# "No learned team finished a map": true on test maps; one validation evaluation did finish a map
log.note("'No learned team finished a map at 1024 ticks' holds for the 2,560 test missions; during training, H-shared "
         "2121493's validation at step 4,194,304 finished 1 of 48 validation maps")
log.save()
