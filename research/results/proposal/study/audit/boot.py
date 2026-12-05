"""Check 2: independent crossed bootstrap (maps shared across sides, seeds resampled per learned arm)."""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import FACT_FNS, P, RES, matrix, pair, scale  # noqa: E402

B = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261204


def resampled_mean(A, map_counts, rng):
    """Mean of A[seed_idx][:, map_idx] for each replicate, via multinomial counts (same law as index resampling)."""
    S, n = A.shape
    AM = A @ map_counts.T                                    # (S, B): per-seed weighted map sums
    if S == 1:
        return AM[0] / n
    sc = rng.multinomial(S, np.full(S, 1 / S), size=map_counts.shape[0])   # (B, S)
    return (sc * AM.T).sum(1) / (S * n)


def contrast_draws(a, b, rng):
    n = a.shape[1]
    mc = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)        # shared map resample
    return resampled_mean(a, mc, rng) - resampled_mean(b, mc, rng)


def interval(draws, sc):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return sc * lo, sc * hi


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for c in P["contrasts"]:
        a, b, _, _ = pair(c)
        out[c["id"]] = interval(contrast_draws(a, b, rng), scale(c["metric"]))
    fact = P["factorial"]
    for metric in fact["metrics"]:
        order = [matrix(fact["arms"][k], fact["setting"], metric)[0] for k in ("full", "difference", "shaping", "shared")]
        n = min(x.shape[1] for x in order)
        order = [x[:, :n] for x in order]
        mc = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
        means = [resampled_mean(x, mc, rng) for x in order]
        sc = 1.0 if metric == "steps" else 100.0
        for name, fn in FACT_FNS.items():
            out[f"FACT-{metric}-{name}"] = interval(fn(*means), sc)
    return out


if __name__ == "__main__":
    out = main()
    ref = {r["id"]: (r["low95"], r["high95"], r["predicted_sign"]) for r in RES["contrasts"]}
    ref.update({f"FACT-{r['metric']}-{r['effect']}": (r["low95"], r["high95"], None) for r in RES["factorial"]})
    focus = ["M1-coverage_auc", "M2-coverage_auc", "M5", "S1-steps", "G-team5-shared", "FACT-complete-difference main effect"]
    print(f"B={B} seed={SEED}")
    print("Requested intervals (mine vs result.json):")
    for k in focus:
        lo, hi = out[k]
        rl, rh, _ = ref[k]
        print(f"  {k:40s} mine [{lo:+.3f}, {hi:+.3f}]  result [{rl:+.3f}, {rh:+.3f}]  dlo={lo - rl:+.3f} dhi={hi - rh:+.3f}")
    print("All intervals: largest deviations (absolute, and relative to interval width):")
    devs = []
    for k, (lo, hi) in out.items():
        rl, rh, pred = ref[k]
        d = max(abs(lo - rl), abs(hi - rh))
        devs.append((d, d / (rh - rl), k, lo, hi, rl, rh))
    for d, rel, k, lo, hi, rl, rh in sorted(devs, reverse=True)[:8]:
        print(f"  {k:40s} max|d|={d:.3f} ({100 * rel:.1f}% of width) mine [{lo:+.3f},{hi:+.3f}] result [{rl:+.3f},{rh:+.3f}]")
    print("Label flips versus result.json under this bootstrap:")
    flips = 0
    for k, (lo, hi) in out.items():
        rl, rh, pred = ref[k]
        if pred is None:
            continue
        lab = lambda l, h: "held" if (l > 0 if pred > 0 else h < 0) else ("contradicted" if (h < 0 if pred > 0 else l > 0) else "not shown")
        if lab(lo, hi) != lab(rl, rh):
            flips += 1
            print(f"  {k}: result.json {lab(rl, rh)} [{rl:+.4f},{rh:+.4f}] -> mine {lab(lo, hi)} [{lo:+.4f},{hi:+.4f}]")
    print("  flips:", flips)
