"""Check 4: every reported number recomputed from the episode files, and an independent bootstrap.

No lunar.* imports. Point estimates must match result.json to 1e-9. The bootstrap is re-implemented (vectorised,
own seed); its intervals should agree with the study's to within Monte Carlo error, and every label must agree.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROTO, Log, matrix, result, scale  # noqa: E402

log = Log("check4_analysis")
RES = result()
rows = {r["id"]: r for r in RES["contrasts"]}
rng = np.random.default_rng(20261207)
B = 10_000


def boot(terms, metric):
    """terms: [(weight, seeds x maps array)]; maps resampled jointly, seeds independently per array."""
    n = terms[0][1].shape[1]
    out = np.zeros(B)
    idx = rng.integers(0, n, (B, n))
    for w, arr in terms:
        s = rng.integers(0, len(arr), (B, len(arr)))
        per_map = arr[s]                      # B x seeds x maps
        out += w * np.take_along_axis(per_map, idx[:, None, :].repeat(len(arr), 1), 2).mean((1, 2))
    return scale(metric) * out


def label(lo, hi, sign):
    if sign is None:
        return None
    if (lo > 0 and sign > 0) or (hi < 0 and sign < 0):
        return "held"
    if (hi < 0 and sign > 0) or (lo > 0 and sign < 0):
        return "contradicted"
    return "not shown"


def study_label(r):
    if r["predicted_sign"] is None:
        return None
    return "held" if r["prediction_held"] else ("contradicted" if r["prediction_contradicted"] else "not shown")


specs = [(c["id"], [(1, c["first"], c["setting"]), (-1, c["second"], c["setting"])], c["metric"], c["predicted_sign"])
         for c in PROTO["contrasts"]]
specs += [(c["id"], [(w, ref, s) for w, ref, s in c["terms"]], c["metric"], c["predicted_sign"]) for c in PROTO["combos"]]
log.check(set(rows) == {s[0] for s in specs}, f"result.json has exactly the {len(specs)} pre-declared contrasts")
worst = 0.0
for cid, terms, metric, sign in specs:
    arrays = [(w, matrix(s, ref, metric)) for w, ref, s in terms]
    point = scale(metric) * sum(w * a.mean() for w, a in arrays)
    r = rows[cid]
    log.check(abs(point - r["difference"]) < 1e-9, f"{cid}: point estimate {point:+.4f} recomputed from episode files")
    draws = boot(arrays, metric)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    width = r["high95"] - r["low95"]
    gap = max(abs(lo - r["low95"]), abs(hi - r["high95"]))
    worst = max(worst, gap / max(width, 1e-9))
    mine, theirs = label(lo, hi, sign), study_label(r)
    log.check(mine == theirs and gap <= 0.1 * max(width, 1e-9),
              f"{cid}: independent interval [{lo:+.2f}, {hi:+.2f}] vs study [{r['low95']:+.2f}, {r['high95']:+.2f}]; "
              f"label {theirs}")
log(f"largest interval-end gap, as a share of the interval width: {worst:.3f}")
# Means reported in result.json recomputed from the episode files.
bad = []
for setting, arms in RES["means"].items():
    for ref, m in arms.items():
        for metric, v in m.items():
            if metric == "seed_sd_area":
                got = float(100 * matrix(setting, ref, "coverage_auc").mean(1).std())
            else:
                got = float(matrix(setting, ref, metric).mean())
            if abs(got - v) > 1e-9:
                bad.append((setting, ref, metric))
log.check(not bad, "every per-arm mean in result.json recomputed from the episode files", str(bad[:5]))
log.save()
