"""Check 3a: every episode file's provenance stamp and the internal consistency of its rows. No lunar.* imports."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A2, DER, MAIN, MAIN_DER, PROTO, Log, read_rows, sha_raw  # noqa: E402

log = Log("check3_stamps")
MAPS_SHA = sha_raw(A2 / "maps/std64.npz")
ENV = {"team_size": 3, "peer": True, "auto_send": False, "blackout": False}
COLS = ["map", "coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction", "seen",
        "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage"]
jobs = [(s, f"{arm}-{seed}", arm, seed) for arm, a in PROTO["arms"].items() for s in a["settings"] for seed in DER["seeds"][arm]]
jobs += [(s, f"hand-{h}", None, h) for h, x in PROTO["hands"].items() for s in x["settings"]]
for setting, name, arm, key in jobs:
    csv_path = A2 / "episodes" / setting / f"{name}.csv"
    stamp = json.loads(csv_path.with_suffix(".json").read_text())
    H = int(PROTO["settings"][setting]["horizon"])
    want = {"draw_seed": DER["draw_seed"], "maps_sha256": MAPS_SHA, "setting": PROTO["settings"][setting], "horizon": H,
            "env": ENV}
    if arm:
        want["checkpoint_sha256"] = sha_raw(A2 / "runs" / arm / str(key) / "best.pt")
    else:
        want["hand"] = PROTO["hands"][key]
    log.check(stamp == want, f"{setting}/{name}: stamp (draw {stamp['draw_seed']}, horizon {stamp['horizon']}, maps "
                             f"{stamp['maps_sha256'][:8]}, {'best.pt ' + stamp['checkpoint_sha256'][:8] if arm else key})",
              "" if stamp == want else json.dumps({k: (stamp.get(k), v) for k, v in want.items() if stamp.get(k) != v}))
    rows = read_rows(csv_path)
    x = {c: np.array([float(r[c]) for r in rows]) for c in COLS}
    ok = (list(rows[0]) == COLS and len(rows) == 256 and np.array_equal(x["map"], np.arange(256))
          and all(np.isfinite(v).all() for v in x.values()))
    fin = x["complete"] == 1
    cons = (np.all((x["coverage"] >= 0) & (x["coverage"] <= 1)) and np.all(np.isin(x["complete"], (0, 1)))
            and np.all(fin == (x["coverage"] == 1)) and np.all(x["steps"][~fin] == H) and np.all(x["steps"][fin] <= H)
            and np.all(x["seen"] + 1e-12 >= x["coverage"]) and np.all(x["poi_time"] <= H)
            and np.all(x["coverage_auc"] <= x["coverage"] + 1e-12))
    log.check(ok and cons, f"{setting}/{name}: 256 rows, maps 0..255, finite, consistent "
                           f"(finished {int(fin.sum())}, mean coverage {100 * x['coverage'].mean():.2f}%)")
# the main-study files the LT-gain contrasts read
for arm in ("F-full", "F-shared"):
    for seed in MAIN_DER["seeds"][arm]:
        p = MAIN / "episodes" / "std64" / f"{arm}-{seed}.csv"
        st = json.loads(p.with_suffix(".json").read_text())
        ok = (st["draw_seed"] == DER["draw_seed"] and st["maps_sha256"] == MAPS_SHA and st["env"] == ENV
              and st["checkpoint_sha256"] == sha_raw(MAIN / "runs" / arm / str(seed) / "best.pt")
              and st["setting"].get("team") == 3 and st["setting"].get("suite") == "std64")
        steps = np.array([float(r["steps"]) for r in read_rows(p)])
        log.check(ok and len(steps) == 256 and np.all(steps <= 512),
                  f"main std64/{arm}-{seed}: same draw, maps, env; best.pt matches; 512-tick missions")
log.save()
