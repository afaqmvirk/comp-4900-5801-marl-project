"""Monte Carlo SD of interval ends (my bootstrap, B=10000) vs the deviation of result.json's bounds."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import boot
from common import P, RES, pair, scale
for cid in ["M4-relay", "S8-steps", "S2-steps", "S7-steps", "S4-steps", "S1-steps", "M5", "M1-coverage_auc"]:
    c = next(x for x in P["contrasts"] if x["id"] == cid)
    r = next(x for x in RES["contrasts"] if x["id"] == cid)
    a, b, _, _ = pair(c)
    L = np.array([boot.interval(boot.contrast_draws(a, b, np.random.default_rng(5000 + k)), scale(c["metric"])) for k in range(30)])
    zlo = (r["low95"] - L[:, 0].mean()) / L[:, 0].std(); zhi = (r["high95"] - L[:, 1].mean()) / L[:, 1].std()
    print(f"{cid:16s} my lo {L[:,0].mean():+.3f}±{L[:,0].std():.3f} (result {r['low95']:+.3f}, z={zlo:+.1f}) | "
          f"my hi {L[:,1].mean():+.3f}±{L[:,1].std():.3f} (result {r['high95']:+.3f}, z={zhi:+.1f})")
