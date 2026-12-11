"""Label robustness of the near-zero intervals under bootstrap Monte Carlo noise (my own bootstrap)."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import boot
from common import P, pair, scale
ids = ["M1-overlap", "S1-coverage_auc", "S4-coverage_auc", "S6-steps"]
K = 50
for cid in ids:
    c = next(x for x in P["contrasts"] if x["id"] == cid)
    a, b, _, _ = pair(c)
    los, his = [], []
    for k in range(K):
        rng = np.random.default_rng(1000 + k)
        lo, hi = boot.interval(boot.contrast_draws(a, b, rng), scale(c["metric"]))
        los.append(lo); his.append(hi)
    los, his = np.array(los), np.array(his)
    pred = c["predicted_sign"]
    held = (los > 0) if pred > 0 else (his < 0)
    con = (his < 0) if pred > 0 else (los > 0)
    print(f"{cid:18s} pred={pred:+d} lo mean {los.mean():+.4f} sd {los.std():.4f} | hi mean {his.mean():+.4f} sd {his.std():.4f} | "
          f"held {held.mean():.0%} contradicted {con.mean():.0%} not shown {(~held & ~con).mean():.0%} over {K} runs of B=10000")
