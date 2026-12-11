"""How stable are the borderline labels under bootstrap Monte Carlo noise (B=10000, 40 seeds)?"""
import numpy as np
from audit_common import paired, crossed_bootstrap
cases = {"P1-overlap": ([("std64x5", "F5-full"), ("std64x5", "F5-shared")], [1, -1], "overlap"),
         "P2": ([("std64x5", "F5-full"), ("std64x5", "F5-shared"), ("std64", "main:F-full"), ("std64", "main:F-shared")], [1, -1, -1, 1], "coverage_auc"),
         "GC-team2": ([("team2", "main:F-cnn"), ("team2", "F-cnn-shared")], [1, -1], "coverage_auc"),
         "T1-useful_send_fraction": ([("std64", "F-w50"), ("std64", "main:F-shared")], [1, -1], "useful_send_fraction"),
         "T2-overlap": ([("std64", "F-w50"), ("std64", "main:F-flat")], [1, -1], "overlap"),
         "T1-coverage_auc": ([("std64", "F-w50"), ("std64", "main:F-shared")], [1, -1], "coverage_auc")}
for name, (specs, w, metric) in cases.items():
    arrs, _ = paired(specs, metric)
    los, his = [], []
    for s in range(40):
        d = 100 * crossed_bootstrap(arrs, w, 10000, np.random.default_rng(1000 + s))
        lo, hi = np.percentile(d, [2.5, 97.5]); los.append(lo); his.append(hi)
    print(f"{name:24} low95 range [{min(los):+.3f},{max(los):+.3f}]  high95 range [{min(his):+.3f},{max(his):+.3f}]")
