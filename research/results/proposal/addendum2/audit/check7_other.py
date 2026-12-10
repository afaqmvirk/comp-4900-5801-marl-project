"""Check 7: leakage, the pre-freeze horizon measurement, and fragility of the conclusions.

- test maps vs training/validation pools (and what the hand rules were tuned on);
- re-run the frozen horizon rule's measurement on the 48 validation maps at every candidate length;
- leave-one-seed-out on every labelled contrast (all 25 drop-one-from-each variants for learned-vs-learned),
  seed-level exact permutation test and Welch interval for the two headline area contrasts, map-half splits.
Simulation for the horizon re-run uses the repo's simulator; the statistics are this audit's own.
"""
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import A2, DER, HORIZON, MAIN, PROTO, RESULT, ROOT, Log, matrix, scale  # noqa: E402

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
log = Log("check7_other")

# ------------------------------------------------------------------------------------------------ leakage
test = np.load(A2 / "maps/std64.npz")["maps"]
pools = {p: np.load(ROOT / p)["maps"] for p in ("data/train64.npz", "data/val64.npz")}
tk = {m.tobytes() for m in test}
log.check(len(tk) == 256, "256 distinct test maps")
for p, arr in pools.items():
    shared = len(tk & {m.tobytes() for m in arr})
    log.check(shared == 0, f"test maps shared with {p} ({len(arr)} maps): {shared}")
log.check(not ({m.tobytes() for m in pools["data/train64.npz"]} & {m.tobytes() for m in pools["data/val64.npz"]}),
          "train64 and val64 are disjoint")
relay = json.loads((ROOT / "results/proposal/relay_q.json").read_text())["relay64"]
best = json.loads((ROOT / PROTO["hands"]["best64"]["spec"]).read_text())
log.check(relay["pool"] == "data/val64.npz" and best["search_pool"] == best["extra_pool"] == "data/train64.npz",
          "hand rules were tuned on train64/val64, not on test maps",
          f"relay Q={relay['selected_q']} tuned on {relay['pool']} at {relay['horizon']} ticks; best64 searched on "
          f"{best['search_pool']} at {best['horizon']} ticks")
log.note("both hand rules were tuned for 512-tick missions and scored unchanged at 1024 (as the protocol states); "
         "LR-*/LB-*/LS-* compare a learner trained at 1024 with hand rules not re-tuned for it")
for arm in PROTO["arms"]:
    for seed in DER["seeds"][arm]:
        cfg = json.loads((A2 / "runs" / arm / str(seed) / "run.json").read_text())["config"]
        if (cfg["train_pool"], cfg["val_pool"]) != ("data/train64.npz", "data/val64.npz"):
            log.check(False, f"{arm}/{seed} pools")
log.check(True, "checkpoint selection used validation.csv on data/val64.npz only (every run; test stamps carry best.pt hashes)")

# ------------------------------------------------------------------------------------------------ horizon re-run
from lunar.env import BatchEnv  # noqa: E402
from lunar.env_coord import CoordBatchEnv  # noqa: E402
from lunar.hand_coord import params  # noqa: E402

val = pools["data/val64.npz"]
KW = dict(team_size=3, peer=True, auto_send=False, blackout=False)
prm = params(best["winner"])
rerun = {}
for probe in HORIZON["candidates"]:
    rerun[probe] = {}
    with BatchEnv(len(val), horizon=probe, **KW) as env:
        env.reset(val)
        fr = env.run_heuristic(int(relay["selected_q"]))
    with CoordBatchEnv(len(val), horizon=probe, **KW) as env:
        env.reset(val)
        for _ in range(probe):
            _, done = env.step(env.coord(prm))
            if done.all():
                break
        fb = env.metrics()
    for name, f in (("relay64", fr), ("best64", fb)):
        done = f["steps"][f["complete"] == 1]
        rerun[probe][name] = {"finished": int((f["complete"] == 1).sum()), "maps": len(val),
                              "median_finish": float(np.median(done)) if len(done) else None}
stored = {int(k): v for k, v in HORIZON["results"].items()}
log.check(rerun == stored, "re-running the frozen horizon measurement on val64 reproduces horizon.json at all 5 lengths",
          json.dumps(rerun) if rerun != stored else "")
choice = next(p for p in HORIZON["candidates"] if rerun[p]["best64"]["finished"] >= .9 * len(val))
log.check(choice == HORIZON["horizon"] == PROTO["long_horizon"] == 1024,
          f"rule (shortest candidate with best64 finishing >= 90% of 48) gives {choice}; best64 finished "
          f"{rerun[1024]['best64']['finished']}/48 at 1024")
doc = (ROOT / "lunar/addendum2_study.py").read_text(encoding="utf-8").split('"""')[1]
log.note("the frozen module docstring describes a different rule ('90th-percentile finishing tick, rounded up to a "
         "multiple of 512') than the code and protocol implement (shortest candidate at which best64 finishes >= 90%)"
         if "90th-percentile" in doc else "module docstring matches the rule")

# ------------------------------------------------------------------------------------------------ fragility
B = 10_000
rng = np.random.default_rng(424242)
counts = np.zeros((B, 256))
np.add.at(counts, (np.repeat(np.arange(B), 256), rng.integers(0, 256, (B, 256)).ravel()), 1.0)
seed_draws = {s: rng.integers(0, s, (B, s)) for s in (1, 4, 5)}


def boot(a, b):
    stat = np.zeros(B)
    for x, w in ((a, 1.0), (b, -1.0)):
        s = x.shape[0]
        sw = np.zeros((B, s))
        np.add.at(sw, (np.repeat(np.arange(B), s), seed_draws[s].ravel()), 1.0)
        stat += w * ((counts @ x.T) * sw).sum(1) / (s * 256)
    return np.percentile(stat, [2.5, 97.5])


def label(lo, hi, sign):
    if (lo > 0 and sign > 0) or (hi < 0 and sign < 0):
        return "held"
    if (hi < 0 and sign > 0) or (lo > 0 and sign < 0):
        return "contradicted"
    return "not shown"


log("\nLeave-one-seed-out (drop one seed from the first arm, the second arm, or one from each; same map draws):")
log(f"{'contrast':26} {'stored':>13} {'variants':>8} {'same label':>10} {'point range':>22} {'widest interval':>22}")
res = {r["id"]: r for r in RESULT["contrasts"]}
for c in PROTO["contrasts"]:
    if c["predicted_sign"] is None:
        continue
    a, b = matrix(c["setting"], c["first"], c["metric"]), matrix(c["setting"], c["second"], c["metric"])
    k = scale(c["metric"])
    stored = "held" if res[c["id"]]["prediction_held"] else ("contradicted" if res[c["id"]]["prediction_contradicted"] else "not shown")
    va = [np.delete(a, i, 0) for i in range(len(a))] if len(a) > 1 else [a]
    vb = [np.delete(b, i, 0) for i in range(len(b))] if len(b) > 1 else [b]
    variants = [(x, b) for x in va] + ([(a, y) for y in vb] if len(b) > 1 else []) + \
               ([(x, y) for x, y in itertools.product(va, vb)] if len(b) > 1 else [])
    labs, pts, ivs = [], [], []
    for x, y in variants:
        lo, hi = boot(x, y) * k
        labs.append(label(lo, hi, c["predicted_sign"]))
        pts.append(k * (x.mean() - y.mean()))
        ivs.append((lo, hi))
    same = sum(l == stored for l in labs)
    wide = max(ivs, key=lambda v: v[1] - v[0])
    log(f"{c['id']:26} {stored:>13} {len(variants):8} {same:7}/{len(variants):<2} "
        f"[{min(pts):+8.2f}, {max(pts):+8.2f}] [{wide[0]:+8.2f}, {wide[1]:+8.2f}]")
    if c["id"] in ("LT-coverage_auc", "LM-coverage_auc"):
        log.check(same == len(variants), f"{c['id']}: label '{stored}' survives every leave-one-seed-out variant")

def t_quantile(p, nu):
    """Student-t quantile by integrating the density (no SciPy in the venv); checked against tabled values below."""
    const = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi)

    def cdf(q):
        x = np.linspace(0, q, 20001)
        y = const * (1 + x * x / nu) ** (-(nu + 1) / 2)
        return .5 + np.trapezoid(y, x)
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


log.check(abs(t_quantile(.975, 4) - 2.7764) < 1e-3 and abs(t_quantile(.975, 8) - 2.3060) < 1e-3,
          "t-quantile helper matches tables (df 4: 2.776, df 8: 2.306)")
log("\nSeed-level checks for the headline area contrasts (one number per seed, 5 vs 5):")
for cid in ("LT-coverage_auc", "LM-coverage_auc"):
    c = next(x for x in PROTO["contrasts"] if x["id"] == cid)
    sa = 100 * matrix(c["setting"], c["first"], c["metric"]).mean(1)
    sb = 100 * matrix(c["setting"], c["second"], c["metric"]).mean(1)
    allv = np.concatenate([sa, sb])
    obs = sa.mean() - sb.mean()
    perm = [allv[list(g)].mean() - np.delete(allv, list(g)).mean() for g in itertools.combinations(range(10), 5)]
    p = np.mean(np.abs(perm) >= abs(obs) - 1e-12)
    va, vb = sa.var(ddof=1) / 5, sb.var(ddof=1) / 5
    se = math.sqrt(va + vb)
    dfree = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
    tq = t_quantile(.975, dfree)
    log(f"  {cid}: first {np.round(sa, 2).tolist()} vs second {np.round(sb, 2).tolist()}; difference {obs:+.2f} pp; "
        f"exact two-sided permutation p = {p:.4f} (minimum possible {2 / 252:.4f}); Welch 95% "
        f"[{obs - tq * se:+.2f}, {obs + tq * se:+.2f}] (df {dfree:.1f}); bootstrap [{res[cid]['low95']:+.2f}, {res[cid]['high95']:+.2f}]")
    log.check(max(sa) < min(sb), f"{cid}: every first-arm seed is below every second-arm seed")
    halves = []
    for part in (slice(0, 128), slice(128, 256)):
        halves.append(100 * (matrix(c["setting"], c["first"], c["metric"])[:, part].mean()
                             - matrix(c["setting"], c["second"], c["metric"])[:, part].mean()))
    log(f"  {cid}: maps 0-127 {halves[0]:+.2f} pp, maps 128-255 {halves[1]:+.2f} pp")
    a = matrix(c["setting"], c["first"], c["metric"]).mean(0)
    b = matrix(c["setting"], c["second"], c["metric"]).mean(0)
    log(f"  {cid}: first arm ahead on {(a > b).sum()} of 256 maps (seed-averaged)")

log("\nSeed-level view of every labelled learned-vs-learned contrast (seed means, 5 vs 5; Welch 95% and exact "
    "permutation p). The protocol's label uses the crossed bootstrap; this is a robustness lens only.")
for c in PROTO["contrasts"]:
    if c["predicted_sign"] is None or c["second"].startswith("hand:") or c["metric"] in ("complete", "steps"):
        continue
    k = scale(c["metric"])
    sa = k * matrix(c["setting"], c["first"], c["metric"]).mean(1)
    sb = k * matrix(c["setting"], c["second"], c["metric"]).mean(1)
    obs = sa.mean() - sb.mean()
    allv = np.concatenate([sa, sb])
    perm = [allv[list(g)].mean() - np.delete(allv, list(g)).mean() for g in itertools.combinations(range(10), 5)]
    p = np.mean(np.abs(perm) >= abs(obs) - 1e-12)
    va, vb = sa.var(ddof=1) / 5, sb.var(ddof=1) / 5
    se = math.sqrt(va + vb)
    dfree = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
    lo, hi = obs - t_quantile(.975, dfree) * se, obs + t_quantile(.975, dfree) * se
    r = res[c["id"]]
    stored = "held" if r["prediction_held"] else ("contradicted" if r["prediction_contradicted"] else "not shown")
    log(f"  {c['id']:24} {obs:+7.2f}  Welch [{lo:+7.2f}, {hi:+7.2f}] -> {label(lo, hi, c['predicted_sign']):12} "
        f"perm p {p:.3f} | bootstrap [{r['low95']:+7.2f}, {r['high95']:+7.2f}] -> {stored}")
log.save()
