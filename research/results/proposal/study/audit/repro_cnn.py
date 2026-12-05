import sys
sys.argv = [sys.argv[0], "16"]
exec(open(__file__.replace("repro_cnn.py", "repro.py")).read().split("compare(\"hand-relay64 @ std64\"")[0])
import numpy as np
for name, ck in [("F-cnn-2745135", S / "runs/F-cnn/2745135/best.pt"), ("F-cnn-3106819", S / "runs/F-cnn/3106819/best.pt"),
                 ("F-cnn-3106819", S / "stalled/F-cnn-3106819/run/best.pt")]:
    got, ref = cnn("std64", ck), stored("std64", name)
    d = np.array([g["coverage_auc"] - r["coverage_auc"] for g, r in zip(got, ref)])
    print(f"{name} {ck.parent.parent.name}/{ck.parent.name}: identical rows {sum(abs(x) < 1e-12 for x in d)}/16, "
          f"mean |d auc| {np.abs(d).mean():.5f}, max {np.abs(d).max():.5f}")
