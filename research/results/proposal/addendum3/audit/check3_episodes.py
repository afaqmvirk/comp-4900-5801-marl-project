"""Check 3: every episode file's sidecar, the pairing with the main study's episodes, and a full re-simulation.

The sidecar and pairing checks use no lunar.* code. The re-simulation replays every new run's deployed checkpoint on
all 256 test maps with lunar's own evaluator (lunar.advised.load + lunar.proposal_train.evaluate, as the study does)
and requires every metric of every row to match the episode file exactly.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A3, DER, MAIN, MAIN_DER, PROTO, ROOT, Log, episode_files, read_rows, sha_raw  # noqa: E402

log = Log("check3_episodes")
METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction",
           "seen", "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage")
ENV = {"team_size": 3, "peer": True, "auto_send": False, "blackout": False}

# 3a. sidecars of the new episodes ---------------------------------------------------------------------------------
for arm, a in PROTO["arms"].items():
    for setting in a["settings"]:
        for seed, path in zip(DER["seeds"][arm], episode_files(setting, arm)):
            stamp = json.loads(path.with_suffix(".json").read_text())
            rows = read_rows(path)
            ok = (stamp["draw_seed"] == MAIN_DER["draw_seed"] and stamp["env"] == ENV
                  and stamp["maps_sha256"] == sha_raw(A3 / "maps" / f"{setting}.npz")
                  and stamp["setting"] == PROTO["settings"][setting]
                  and stamp["checkpoint_sha256"] == sha_raw(A3 / "runs" / arm / str(seed) / "best.pt")
                  and [int(r["map"]) for r in rows] == list(range(256)) and list(rows[0])[1:] == list(METRICS))
            log.check(ok, f"{setting}/{arm}-{seed}: sidecar (main draw seed, maps, deployed checkpoint, env) and 256 rows")

# 3b. the main-study episodes they pair with ----------------------------------------------------------------------------
for ref, setting in (("main:F-full", "std64"), ("main:F-shared", "std64"), ("main:S-full", "std32"),
                     ("main:S-shared", "std32"), ("main:S-ippo", "std32")):
    good = True
    for path in episode_files(setting, ref):
        stamp = json.loads(path.with_suffix(".json").read_text())
        good &= (stamp["draw_seed"] == MAIN_DER["draw_seed"] and stamp["env"] == ENV
                 and stamp["maps_sha256"] == sha_raw(MAIN / "maps" / f"{setting}.npz")
                 and [int(r["map"]) for r in read_rows(path)] == list(range(256)))
    log.check(good, f"{setting}/{ref}: 5 episode files on the same maps and action draw, 256 rows each")

# 3c. full re-simulation with the study's evaluator ----------------------------------------------------------------
sys.path.insert(0, str(ROOT))
import os  # noqa: E402

os.chdir(ROOT)
import torch  # noqa: E402

torch.set_num_threads(4)
from lunar.advised import load  # noqa: E402
from lunar.proposal_train import evaluate  # noqa: E402

mismatched = 0
for arm, a in PROTO["arms"].items():
    for setting in a["settings"]:
        maps = np.load(A3 / "maps" / f"{setting}.npz")["maps"]
        for seed, path in zip(DER["seeds"][arm], episode_files(setting, arm)):
            rows = evaluate(maps, load(A3 / "runs" / arm / str(seed) / "best.pt")[0], horizon=512,
                            seed=MAIN_DER["draw_seed"], kwargs=ENV)
            saved = read_rows(path)
            diff = [(i, k) for i, (r, s) in enumerate(zip(rows, saved)) for k in METRICS if float(r[k]) != float(s[k])]
            mismatched += bool(diff)
            log.check(len(rows) == len(saved) == 256 and not diff,
                      f"{setting}/{arm}-{seed}: re-simulated 256 maps match the episode file exactly", f"{diff[:3]}")
log(f"re-simulated runs with any mismatch: {mismatched}")
log.save()
