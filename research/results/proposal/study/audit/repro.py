"""Spot reproduction: re-run a few episodes from the checkpoints/hand rules and compare with the stored CSV rows.
Uses the repo's simulator and policy loaders (not its analysis code); writes nothing to the repo."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(r"C:/Users/afaqv/Carleton/COMP5801/lunar-fair-retest/research")
sys.path.insert(0, str(R))
import os
os.chdir(R)
import torch  # noqa: E402

torch.set_num_threads(1)
S = R / "results/proposal/study"
P = json.loads((S / "protocol.json").read_text())
D = json.loads((S / "derived.json").read_text())
DRAW = D["draw_seed"]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
COLS = ["coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction", "relay_cells", "sends"]


def stored(setting, name):
    with (S / "episodes" / setting / f"{name}.csv").open(newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)][:K]


def maps_for(setting):
    s = P["settings"][setting]
    with np.load(S / "maps" / f"{s['suite']}.npz") as z:
        return z["maps"][:K]


def env_kw(setting, comm="broadcast"):
    s = P["settings"][setting]
    comm = s.get("comm") or comm
    return {"team_size": s["team"], "peer": comm != "lander_only", "auto_send": comm == "auto",
            "blackout": bool(s.get("blackout", False))}


def compare(label, got, ref):
    exact = sum(all(abs(g[c] - r[c]) < 1e-9 for c in COLS) for g, r in zip(got, ref))
    close = sum(abs(g["coverage_auc"] - r["coverage_auc"]) < 1e-3 for g, r in zip(got, ref))
    print(f"{label:55s} rows identical on all metrics: {exact}/{len(ref)}; coverage_auc within 0.001: {close}/{len(ref)}")


def hand_relay(setting, q):
    from lunar.env import BatchEnv
    with BatchEnv(K, horizon=512, **env_kw(setting)) as env:
        env.reset(maps_for(setting))
        final = env.run_heuristic(q)
    return [{c: float(final[c][i]) for c in COLS} for i in range(K)]


def advised(setting, arm, seed):
    from lunar.advised import load
    from lunar.proposal_train import evaluate
    rows = evaluate(maps_for(setting), load(S / "runs" / arm / str(seed) / "best.pt")[0], horizon=512, seed=DRAW,
                    kwargs=env_kw(setting, P["arms"][arm].get("comm", "broadcast")))
    return rows


def cnn(setting, ckpt):
    from lunar.mapnet import evaluate, load
    return evaluate(maps_for(setting), load(ckpt, "cpu")[0], None, horizon=512, seed=DRAW, kwargs=env_kw(setting))


def prim(setting, arm, seed):
    from lunar.evaluate import evaluate
    kw = env_kw(setting)
    return evaluate(S / "maps" / f"{P['settings'][setting]['suite']}.npz", S / "runs" / arm / str(seed) / "best.pt",
                    "learned", n=kw["team_size"], horizon=512, peer=kw["peer"], auto_send=kw["auto_send"],
                    blackout=kw["blackout"], seed=DRAW, batch=64, only=list(range(K)))


compare("hand-relay64 @ std64", hand_relay("std64", 48), stored("std64", "hand-relay64"))
compare("hand-relay64 @ team5", hand_relay("team5", 48), stored("team5", "hand-relay64"))
compare("F-full-1215109 @ std64", advised("std64", "F-full", 1215109), stored("std64", "F-full-1215109"))
compare("F-full-1215109 @ listen_nopeer", advised("listen_nopeer", "F-full", 1215109), stored("listen_nopeer", "F-full-1215109"))
compare("F-lander-2854376 @ std64", advised("std64", "F-lander", 2854376), stored("std64", "F-lander-2854376"))
compare("S-auto-3181861 @ std32", advised("std32", "S-auto", 3181861), stored("std32", "S-auto-3181861"))
compare("S-gru-1431621 @ std32", prim("std32", "S-gru", 1431621), stored("std32", "S-gru-1431621"))
ref = stored("std64", "F-cnn-3106819")
compare("F-cnn-3106819 RERUN best.pt (CPU) vs stored", cnn("std64", S / "runs/F-cnn/3106819/best.pt"), ref)
compare("F-cnn-3106819 STALLED best.pt (CPU) vs stored", cnn("std64", S / "stalled/F-cnn-3106819/run/best.pt"), ref)
