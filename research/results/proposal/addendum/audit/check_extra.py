"""Bonus: markdown means tables and validation-curve rows vs own recomputation."""
import csv
import re
import numpy as np
from audit_common import ROOT, ADD, PROTO, DER, matrix

md = (ROOT / "PROPOSAL_ADDENDUM_RESULT.md").read_text(encoding="utf-8")
bad, n = [], 0
setting = None
for line in md.splitlines():
    m = re.match(r"\*\*(\w+)\*\*$", line.strip())
    if m:
        setting = m.group(1)
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if setting and len(cells) == 9 and cells[0] not in ("Controller", "---"):
        ref = cells[0]
        want = [float(x) for x in cells[1:]]
        mine = []
        for k, sc in (("coverage_auc", 100), ("coverage", 100), ("complete", 100), ("steps", 1), ("poi_time", 1),
                      ("overlap", 100), ("useful_send_fraction", 100)):
            mine.append(sc * matrix(setting, ref, k)[0].mean())
        mine.append(100 * matrix(setting, ref, "coverage_auc")[0].mean(1).std())
        dec = [len(c.split(".")[1]) if "." in c else 0 for c in cells[1:]]
        for w, x, d in zip(want, mine, dec):
            if abs(round(x, d) - w) > 10 ** -d / 2 + 1e-9:
                bad.append((setting, ref, w, x))
        n += 1
print(f"means rows checked {n}; mismatches {bad}")

# validation curves: every 1,048,576 steps = every other row of validation.csv
nb = 0
for line in md.splitlines():
    m = re.match(r"\| (F[\w-]+) \| ([0-9.±, ]+) \|$", line.strip())
    if not m:
        continue
    arm = m.group(1)
    vals = []
    for s in DER["seeds"][arm]:
        with open(ADD / "runs" / arm / str(s) / "validation.csv", newline="") as f:
            vals.append([100 * float(r["coverage_auc"]) for r in csv.DictReader(f)])
    a = np.array(vals)[:, ::2]
    got = [f"{mu:.1f}±{sd:.1f}" for mu, sd in zip(a.mean(0), a.std(0))]
    want = [x.strip() for x in m.group(2).split(",")]
    if got != want:
        nb += 1
        print("curve mismatch", arm, got, want)
print("validation curve rows checked; mismatching rows:", nb)
