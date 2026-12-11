"""Check 3: own crossed bootstrap (maps jointly, seeds independently per array)."""
import sys

import numpy as np

from audit_common import PROTO, RESULT, UNSCALED, paired, crossed_bootstrap

B = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
rng = np.random.default_rng(SEED)
tuned = RESULT["selection"]["tuned_arm"]
res = {r["id"]: r for r in RESULT["contrasts"]}
FOCUS = {"T1-coverage_auc", "C1-coverage_auc", "GC-team5", "P1-coverage_auc", "P1-overlap", "P2"}


def label(lo, hi, sign):
    if sign is None:
        return "-"
    if (lo > 0) if sign > 0 else (hi < 0):
        return "held"
    if (hi < 0) if sign > 0 else (lo > 0):
        return "contradicted"
    return "not shown"


jobs = []
for ct in PROTO["contrasts"]:
    first = tuned if ct["first"] == "tuned" else ct["first"]
    jobs.append((ct["id"], [(ct["setting"], first), (ct["setting"], ct["second"])], [1, -1], ct["metric"], ct["predicted_sign"]))
for cb in PROTO["combos"]:
    jobs.append((cb["id"], [(s, ref) for _, ref, s in cb["terms"]], [w for w, _, _ in cb["terms"]], cb["metric"], cb["predicted_sign"]))

print(f"B={B} seed={SEED}")
worst = 0.0
for cid, specs, w, metric, sign in jobs:
    arrs, maps = paired(specs, metric)
    sc = 1 if metric in UNSCALED else 100
    draws = sc * crossed_bootstrap(arrs, w, B, rng)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    r = res[cid]
    d = max(abs(lo - r["low95"]), abs(hi - r["high95"]))
    lab, rlab = label(lo, hi, sign), label(r["low95"], r["high95"], sign)
    mark = "*" if cid in FOCUS else " "
    if cid in FOCUS:
        worst = max(worst, d)
    flip = "  LABEL DIFFERS" if lab != rlab else ""
    print(f"{mark}{cid:24} mine [{lo:+7.3f},{hi:+7.3f}] json [{r['low95']:+7.3f},{r['high95']:+7.3f}] "
          f"max|d|={d:.3f} {lab}{flip}")
print(f"worst deviation over the six focus contrasts: {worst:.3f}")
