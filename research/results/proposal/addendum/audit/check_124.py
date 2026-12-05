"""Checks 1 (w selection), 2 (point estimates vs result.json and markdown), 4 (labels and tally)."""
import csv
import re

import numpy as np

from audit_common import ADD, MAIN, PROTO, DER, MAIN_DER, RESULT, ROOT, UNSCALED, paired

problems = []

# ------------------------------------------------------------------ check 1
print("=== CHECK 1: w selection ===")
best = {}
for w, ref in PROTO["selection"]["candidates"].items():
    if ref.startswith("main:"):
        base, arm, seeds = MAIN / "runs", ref[5:], MAIN_DER["seeds"][ref[5:]]
    else:
        base, arm, seeds = ADD / "runs", ref, DER["seeds"][ref]
    maxima = []
    for s in seeds:
        with open(base / arm / str(s) / "validation.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        maxima.append(max(float(r["coverage_auc"]) for r in rows))
        last = int(float(rows[-1]["steps"]))
        if last != 8388608:
            problems.append(f"{ref} {s} validation ends at {last}")
    best[w] = float(np.mean(maxima))
    print(f"w={w:5} {ref:12} per-seed max {[round(x, 4) for x in maxima]} mean {best[w]:.6f} "
          f"(result.json {RESULT['selection']['mean_best_validation_area'][w]:.6f})")
    if abs(best[w] - RESULT["selection"]["mean_best_validation_area"][w]) > 1e-12:
        problems.append(f"selection mean mismatch for w={w}")
top = max(best.values())
chosen = min((w for w in best if best[w] == top), key=float)  # ties -> smaller w
tuned = PROTO["selection"]["candidates"][chosen]
print(f"chosen w={chosen} tuned={tuned}; result.json chosen={RESULT['selection']['chosen_w']} tuned={RESULT['selection']['tuned_arm']}")
if (chosen, tuned) != (RESULT["selection"]["chosen_w"], RESULT["selection"]["tuned_arm"]):
    problems.append("chosen w mismatch")
gap = sorted(best.values())[-1] - sorted(best.values())[-2]
print(f"margin over runner-up: {100*gap:.3f} pp")

# ------------------------------------------------------------------ markdown parse
md = (ROOT / "PROPOSAL_ADDENDUM_RESULT.md").read_text(encoding="utf-8")
mdrows = {}
for line in md.splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 8 and cells[0] not in ("Contrast", "---"):
        mdrows[cells[0]] = cells
mdsel = {}
for line in md.splitlines():
    m = re.match(r"\|\s*([0-9.]+)\s*\|\s*`([^`]+)`\s*\|\s*([0-9.]+)\s*\|", line)
    if m:
        mdsel[m.group(1)] = (m.group(2), float(m.group(3)))
for w in best:
    if w not in mdsel or mdsel[w][0] != PROTO["selection"]["candidates"][w] or abs(mdsel[w][1] - round(100 * best[w], 2)) > 0.005:
        problems.append(f"markdown selection row for w={w}: {mdsel.get(w)} vs {100*best[w]:.2f}")
print("markdown selection rows:", mdsel)
if f"**w = {chosen}** (`{tuned}`)" not in md:
    problems.append("markdown chosen w text mismatch")


def fnum(s):
    return float(s.replace("−", "-").replace("+", ""))


def label(lo, hi, sign):
    if sign is None:
        return None
    if (lo > 0) if sign > 0 else (hi < 0):
        return "held"
    if (hi < 0) if sign > 0 else (lo > 0):
        return "contradicted"
    return "not shown"


# ------------------------------------------------------------------ check 2 + 4
print("\n=== CHECK 2 / 4: point estimates and labels ===")
res = {r["id"]: r for r in RESULT["contrasts"]}
tally = {"held": 0, "contradicted": 0, "not shown": 0}
maxdev = 0.0
for ct in PROTO["contrasts"]:
    first = tuned if ct["first"] == "tuned" else ct["first"]
    (a, b), maps = paired([(ct["setting"], first), (ct["setting"], ct["second"])], ct["metric"])
    sc = 1 if ct["metric"] in UNSCALED else 100
    diff = sc * (a.mean() - b.mean())
    fm, sm = sc * a.mean(), sc * b.mean()
    higher = int((a.mean(1) > b.mean()).sum())
    r = res[ct["id"]]
    dev = max(abs(diff - r["difference"]), abs(fm - r["first_mean"]), abs(sm - r["second_mean"]))
    maxdev = max(maxdev, dev)
    ok = dev < 0.01 and higher == r["seeds_higher"] and r["first_resolved"] == first and r["maps"] == len(maps) \
        and maps == list(range(len(maps)))
    lab = label(r["low95"], r["high95"], ct["predicted_sign"])
    rlab = None if ct["predicted_sign"] is None else (
        "held" if r["prediction_held"] else "contradicted" if r["prediction_contradicted"] else "not shown")
    if r["prediction_held"] and r["prediction_contradicted"]:
        problems.append(f"{ct['id']} both held and contradicted")
    md_row = mdrows.get(ct["id"])
    md_ok = md_row is not None
    if md_row:
        md_diff = fnum(md_row[3])
        lo_s, hi_s = md_row[4].strip("[]").split(",")
        md_lab = md_row[7].replace("*", "").strip() or None
        md_pred = {"+": 1, "−": -1, "-": -1, "": None}[md_row[6]]
        md_ok = (abs(md_diff - round(diff, 2)) < 0.0051 and abs(fnum(lo_s) - round(r["low95"], 2)) < 0.0051
                 and abs(fnum(hi_s) - round(r["high95"], 2)) < 0.0051 and md_row[5] == f"{higher}/5"
                 and md_lab == lab and md_pred == ct["predicted_sign"]
                 and md_row[1].replace("−", "-") == f"{first} - {ct['second']}" and md_row[2] == ct["metric"])
    if lab is not None:
        tally[lab] += 1
    flag = "" if (ok and lab == rlab and md_ok) else "  <-- MISMATCH"
    if flag:
        problems.append(f"{ct['id']}: ok={ok} lab={lab} rlab={rlab} md_ok={md_ok}")
    print(f"{ct['id']:24} {first:12}-{ct['second']:15} {ct['metric']:21} mine {diff:+9.4f} json {r['difference']:+9.4f} "
          f"maps {len(maps)} hi {higher}/{r['seeds_higher']} [{r['low95']:+.2f},{r['high95']:+.2f}] {lab}{flag}")

# P2
for cb in PROTO["combos"]:
    specs = [(s, ref) for _, ref, s in cb["terms"]]
    w = [x for x, _, _ in cb["terms"]]
    arrs, maps = paired(specs, cb["metric"])
    parts = [100 * x.mean() for x in arrs]
    diff = sum(wi * p for wi, p in zip(w, parts))
    r = res[cb["id"]]
    dev = max([abs(diff - r["difference"])] + [abs(p - q) for p, q in zip(parts, r["parts"])])
    maxdev = max(maxdev, dev)
    lab = label(r["low95"], r["high95"], cb["predicted_sign"])
    rlab = "held" if r["prediction_held"] else "contradicted" if r["prediction_contradicted"] else "not shown"
    tally[lab] += 1
    md_row = mdrows.get("P2")
    md_ok = md_row is not None and abs(fnum(md_row[3]) - round(diff, 2)) < 0.0051 and md_row[7].replace("*", "") == lab
    print(f"P2 parts mine {[round(p, 4) for p in parts]} json {[round(p, 4) for p in r['parts']]} maps {len(maps)} "
          f"({maps[0]}..{maps[-1]}) diff mine {diff:+.4f} json {r['difference']:+.4f} [{r['low95']:+.2f},{r['high95']:+.2f}] "
          f"{lab} (json {rlab}) md_ok={md_ok}")
    if dev >= 0.01 or lab != rlab or not md_ok or len(maps) != 256:
        problems.append("P2 mismatch")
    if not re.search(r"its parts are 63\.20, 66\.02, 51\.30, 53\.35", md):
        problems.append("P2 parts sentence")

print(f"\nmax |mine - result.json| over all point estimates/means: {maxdev:.2e}")
checked = sum(tally.values())
print(f"tally from rule: {checked} checked, {tally}")
m = re.search(r"(\d+) checked, (\d+) held, (\d+) contradicted, (\d+) not shown", md)
print("markdown tally:", m.groups())
if tuple(map(int, m.groups())) != (checked, tally["held"], tally["contradicted"], tally["not shown"]):
    problems.append("tally mismatch")
print("rows in markdown not in protocol:", sorted(set(mdrows) - {c["id"] for c in PROTO["contrasts"]} - {"P2"}))
print("\nPROBLEMS:", problems or "none")
