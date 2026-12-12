"""Re-implement (not import) the frozen bootstrap's RNG call sequence, seeded with the draw seed, to see whether
result.json's intervals are exactly what the frozen procedure yields on the current episode files."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import D, FACT_FNS, P, RES, matrix, pair, scale
B = P["bootstrap"]
rng = np.random.default_rng(D["draw_seed"])

def draws_for(fn, arrays):
    n = arrays[0].shape[1]
    out = np.empty(B)
    for i in range(B):
        maps = rng.integers(0, n, n)
        rs = [a[rng.integers(0, len(a), len(a))][:, maps] if len(a) > 1 else a[:, maps] for a in arrays]
        out[i] = fn(*[r.mean() for r in rs])
    return out

worst = 0.0
for c in P["contrasts"]:
    a, b, _, _ = pair(c)
    lo, hi = scale(c["metric"]) * np.percentile(draws_for(lambda x, y: x - y, [a, b]), [2.5, 97.5])
    r = next(x for x in RES["contrasts"] if x["id"] == c["id"])
    worst = max(worst, abs(lo - r["low95"]), abs(hi - r["high95"]))
fact = P["factorial"]
for metric in fact["metrics"]:
    order = [matrix(fact["arms"][k], fact["setting"], metric)[0] for k in ("full", "difference", "shaping", "shared")]
    sc = 1.0 if metric == "steps" else 100.0
    for name, fn in FACT_FNS.items():
        lo, hi = sc * np.percentile(draws_for(fn, order), [2.5, 97.5])
        r = next(x for x in RES["factorial"] if x["metric"] == metric and x["effect"] == name)
        worst = max(worst, abs(lo - r["low95"]), abs(hi - r["high95"]))
print(f"exact replay of the frozen bootstrap (seed {D['draw_seed']}, B={B}): max |bound - result.json| = {worst:.3e}")
