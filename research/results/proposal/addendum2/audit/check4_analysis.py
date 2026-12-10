"""Check 4: recompute every contrast, interval, label, mean and validation curve from the raw files.

No import of lunar.addendum2_study / lunar.proposal_study. Two bootstraps:
(a) a from-scratch re-implementation of the protocol's crossed bootstrap consuming the frozen bootstrap seed in the
    same order (should reproduce result.json exactly if the analysis ran as frozen);
(b) an independent vectorised crossed bootstrap (multinomial counts) with an unrelated seed (should be close).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A2, DER, PROTO, RESULT, Log, matrix, scale  # noqa: E402

log = Log("check4_analysis")
B = int(PROTO["bootstrap"])
log.check(B == 10_000, "protocol bootstrap draws = 10,000")
res = {r["id"]: r for r in RESULT["contrasts"]}
log.check([c["id"] for c in PROTO["contrasts"]] == [r["id"] for r in RESULT["contrasts"]],
          f"result.json has the {len(PROTO['contrasts'])} protocol contrasts in protocol order")
for c in PROTO["contrasts"]:
    r = res[c["id"]]
    same = all(r[k] == c[k] for k in ("setting", "first", "second", "metric", "predicted_sign"))
    if not same:
        log.check(False, f"{c['id']}: result.json definition equals the protocol's")


def label(lo, hi, sign):
    if sign is None:
        return None
    if (lo > 0 and sign > 0) or (hi < 0 and sign < 0):
        return "held"
    if (hi < 0 and sign > 0) or (lo > 0 and sign < 0):
        return "contradicted"
    return "not shown"


def replay(a, b, rng):
    """Same procedure as the protocol (maps shared, seeds per arm), written independently."""
    n = a.shape[1]
    out = np.empty(B)
    for i in range(B):
        cols = rng.integers(0, n, n)
        parts = []
        for x in (a, b):
            if x.shape[0] > 1:
                parts.append(x[rng.integers(0, x.shape[0], x.shape[0])][:, cols].mean())
            else:
                parts.append(x[:, cols].mean())
        out[i] = parts[0] - parts[1]
    return out


def vectorised(a, b, rng):
    n = a.shape[1]
    counts = np.zeros((B, n))
    np.add.at(counts, (np.repeat(np.arange(B), n), rng.integers(0, n, (B, n)).ravel()), 1.0)
    stat = np.zeros(B)
    for x, w in ((a, 1.0), (b, -1.0)):
        s = x.shape[0]
        if s > 1:
            seeds = np.zeros((B, s))
            np.add.at(seeds, (np.repeat(np.arange(B), s), rng.integers(0, s, (B, s)).ravel()), 1.0)
        else:
            seeds = np.ones((B, 1))
        stat += w * ((counts @ x.T) * seeds).sum(1) / (s * n)
    return stat


rng_a = np.random.default_rng(DER["bootstrap_seed"])
rng_b = np.random.default_rng(777001)
tables = {}
log(f"\n{'contrast':24} {'point':>9} {'result.json interval':>22} {'replay interval':>22} {'fresh-seed interval':>22}  label")
max_gap = 0.0
for c in PROTO["contrasts"]:
    a, b = matrix(c["setting"], c["first"], c["metric"]), matrix(c["setting"], c["second"], c["metric"])
    tables[c["id"]] = (a, b)
    k = scale(c["metric"])
    point = k * (a.mean() - b.mean())
    r = res[c["id"]]
    d1 = k * replay(a, b, rng_a)
    lo1, hi1 = np.percentile(d1, [2.5, 97.5])
    d2 = k * vectorised(a, b, rng_b)
    lo2, hi2 = np.percentile(d2, [2.5, 97.5])
    exact = math.isclose(lo1, r["low95"], abs_tol=1e-9) and math.isclose(hi1, r["high95"], abs_tol=1e-9)
    gap = max(abs(lo2 - r["low95"]), abs(hi2 - r["high95"]))
    width = r["high95"] - r["low95"]
    max_gap = max(max_gap, gap / width if width > 0 else 0)
    lab = label(r["low95"], r["high95"], c["predicted_sign"])
    stored = None if c["predicted_sign"] is None else (
        "held" if r["prediction_held"] else ("contradicted" if r["prediction_contradicted"] else "not shown"))
    log(f"{c['id']:24} {point:+9.3f} [{r['low95']:+8.3f}, {r['high95']:+8.3f}] [{lo1:+8.3f}, {hi1:+8.3f}] "
        f"[{lo2:+8.3f}, {hi2:+8.3f}]  {stored or '-'}")
    log.check(math.isclose(point, r["difference"], rel_tol=1e-12, abs_tol=1e-9), f"{c['id']}: point estimate")
    log.check(exact, f"{c['id']}: replayed bootstrap reproduces result.json's interval exactly")
    log.check(gap <= max(0.12 * width, 1e-9), f"{c['id']}: fresh-seed bootstrap interval within 12% of the width",
              f"gap {gap:.3f}, width {width:.3f}")
    log.check(lab == stored and label(lo2, hi2, c["predicted_sign"]) == stored,
              f"{c['id']}: label '{stored}' follows from the interval and predicted sign (also under the fresh seed)")
    # other stored fields
    hi_seeds = int((a.mean(1) > b.mean()).sum()) if a.shape[0] > 1 else None
    log.check(math.isclose(r["first_mean"], k * a.mean(), rel_tol=1e-12) and
              math.isclose(r["second_mean"], k * b.mean(), rel_tol=1e-12, abs_tol=1e-12) and
              r["seeds"] == a.shape[0] and r["maps"] == a.shape[1] == b.shape[1] == 256 and r["seeds_higher"] == hi_seeds,
              f"{c['id']}: first/second means, seeds {a.shape[0]}x{b.shape[0]}, maps 256, seeds_higher {hi_seeds}")
log(f"\nlargest |fresh-seed - stored| interval-end gap as a share of interval width: {100 * max_gap:.1f}%")

# predictions summary
preds = [r for r in RESULT["contrasts"] if r["predicted_sign"] is not None]
n_held = sum(r["prediction_held"] for r in preds)
n_con = sum(r["prediction_contradicted"] for r in preds)
log.check((len(preds), n_held, n_con, len(preds) - n_held - n_con) == (15, 2, 9, 4),
          f"predictions: {len(preds)} checked, {n_held} held, {n_con} contradicted, {len(preds) - n_held - n_con} not shown")

# units
for c in PROTO["contrasts"]:
    r = res[c["id"]]
    unit = "ticks" if c["metric"] in ("steps", "poi_time") else "percentage points"
    if c["metric"] not in ("steps", "poi_time") and abs(r["first_mean"]) > 100.0001:
        log.check(False, f"{c['id']}: a percentage above 100")
log("units: steps and poi_time are in ticks (scale 1); coverage_auc, coverage, complete, overlap and "
    "useful_send_fraction are fractions x 100, i.e. percentage points")

# means table
for setting, names in RESULT["means"].items():
    for name, m in names.items():
        ref = name if (name.startswith("hand:") or name.startswith("main:")) else name
        bad = []
        for metric in ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction"):
            v = matrix(setting, ref, metric).mean()
            if not math.isclose(v, m[metric], rel_tol=1e-12, abs_tol=1e-12):
                bad.append(metric)
        if "seed_sd_area" in m:
            sd = 100 * matrix(setting, ref, "coverage_auc").mean(1).std()
            if not math.isclose(sd, m["seed_sd_area"], rel_tol=1e-9):
                bad.append("seed_sd_area")
        log.check(not bad, f"means[{setting}][{name}] recomputed from the CSVs (raw fractions; SD of seed means, ddof=0, x100)",
                  str(bad))
want_names = {"std64": ["L-full", "L-shared", "main:F-full", "main:F-shared"],
              "std64long": ["H-full", "H-shared", "hand:relay64", "hand:best64"]}
log.check({s: list(v) for s, v in RESULT["means"].items()} == want_names, "means table rows are the expected controllers")

# validation curves
for arm in PROTO["arms"]:
    v = []
    for seed in DER["seeds"][arm]:
        with (A2 / "runs" / arm / str(seed) / "validation.csv").open(newline="") as f:
            v.append([float(r["coverage_auc"]) for r in csv.DictReader(f)])
    arr = 100 * np.array(v)
    mean, sd = arr.mean(0).round(2).tolist(), arr.std(0).round(2).tolist()
    stored = RESULT["validation_curves"][arm]
    log.check(stored["mean"] == mean and stored["sd"] == sd and len(mean) == 25,
              f"validation curve {arm}: 25 points (every 1,048,576 steps) match validation.csv (mean, SD ddof=0)")
log.check(RESULT["long_horizon"] == 1024 == PROTO["long_horizon"], "long horizon 1024 in result.json and protocol")
from common import sha_norm  # noqa: E402
log.check(RESULT["protocol_sha256"] == sha_norm(A2 / "protocol.json") and RESULT["derived_sha256"] == sha_norm(A2 / "derived.json"),
          "result.json records the current protocol.json and derived.json hashes")
log.save()
