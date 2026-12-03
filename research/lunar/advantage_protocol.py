"""Build results/advantage/confirm/protocol.json for the frozen confirmation (see ADVANTAGE_PROTOCOL.md).

Every choice here was made from development evidence only (results/advantage/dev/log.csv, whose hash is
recorded). The confirmation maps, seeds and draws do not exist yet: lunar.confirm2.prepare derives them
from the freezing commit's hash and a drand beacon round published after the freeze.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time

from .confirm2 import sha_norm

ADVICE_SRC = Path("results/advantage/dev/coordspec-interim/selected.json")
DRAND_CHAIN = "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce"
DRAND_GENESIS, DRAND_PERIOD = 1595431050, 30
CODE = ["lunar/advised2.py", "lunar/advised.py", "lunar/coord_advised.py", "lunar/hand_coord.py", "lunar/env_coord.py",
        "lunar/hand_full.py", "lunar/hand_search.py", "lunar/confirm2.py", "lunar/advantage.py", "lunar/advantage_protocol.py",
        "lunar/learn.py", "lunar/env.py", "lunar/evaluate.py", "lunar/maps.py", "lunar/decision_baselines.py",
        "lunar/hybrid.py", "native/sim.cpp", "native/sim.hpp", "native/features.cpp", "native/features.hpp",
        "native/coord.cpp", "native/coord.hpp", "native/bridge_coord.cpp", "native/bridge.cpp"]
HANDS = {
    "std": "results/advantage/hand/coordW512-final",
    "dense": "results/advantage/hand/denseW512-final",
    "sparse": "results/advantage/hand/sparseW512-final",
    "advice": "results/advantage/confirm/advice",
    "std_v1": "results/advantage/hand/coord512-final",
    "dense_v1": "results/advantage/hand/dense512-final",
    "sparse_v1": "results/advantage/hand/sparse512-final",
    "full": "results/advantage/hand/full512-final",
    "adaptive019": "results/decision/baselines_short",
}


def build(out, smoke=False):
    out = Path(out)
    (out / "advice").mkdir(parents=True, exist_ok=True)
    advice = json.loads(ADVICE_SRC.read_text())
    advice["note"] = ("coord-04617: a full-stage candidate (rank 35 of 1,024) of the first teammate-aware search "
                      "(results/advantage/hand/coord512), used as the main arm's advice rule because development "
                      "learners advised by it scored highest; it is also one of the declared hand comparators")
    (out / "advice" / "selected.json").write_text(json.dumps(advice, indent=2) + "\n", encoding="utf-8")
    hands = dict(HANDS, advice=str(out / "advice").replace("\\", "/"))
    if smoke:
        # Smoke tests may run before the widened searches finish: fall back to the first-round winners.
        for k in ("std", "dense", "sparse"):
            if not (Path(hands[k]) / "selected.json").exists():
                hands[k] = hands[f"{k}_v1"]
    steps = ["--steps", "8192", "--eval-every", "8192"] if smoke else ["--steps", "8388608", "--eval-every", "524288"]
    long = ["--gamma", "0.997", "--lam", "0.97"]
    learned = {
        "main": {"seeds": 1 if smoke else 12,
                 "args": ["--variant", "shared", *steps, "--advice", "coord", "--coord-spec",
                          f"{hands['advice']}/selected.json", "--coord-prior", "4", *long],
                 "description": "MAPPO given hand rule coord-04617's suggestion as an input with initial preference 4 "
                                "(plus own-map features and Q4/Q32/Q128 planner suggestions), shared reward, "
                                "discount 0.997, GAE lambda 0.97, 8,388,608 steps, best validation checkpoint"},
        "input_only": {"seeds": 1 if smoke else 10,
                       "args": ["--variant", "shared", *steps, "--advice", "coord", "--coord-spec",
                                f"{hands['std']}/selected.json", "--prior-vec", "0,2,0,0"],
                       "description": "MAPPO given the P1 comparator's own rule (std) as an input with zero initial "
                                      "weight; it starts like the planner-advised learner, discount 0.99"},
        "plain": {"seeds": 1 if smoke else 10, "args": ["--variant", "shared", *steps, *long],
                  "description": "MAPPO with no hand-rule input: own-map features and planner suggestions only, "
                                 "shared reward, discount 0.997, GAE lambda 0.97"},
        "per_rover": {"seeds": 1 if smoke else 6,
                      "args": ["--variant", "full", *steps, "--advice", "coord", "--coord-spec",
                               f"{hands['advice']}/selected.json", "--coord-prior", "4", *long],
                      "description": "main with the proposal's per-rover reward (0.25 team + 0.75 deletion credit + "
                                     "potential shaping); its shaping discount is fixed at 0.99 in the simulator"},
    }
    all_hands = list(HANDS)
    suites = {"standard": {"hazard": 0.15, "maps": 6 if smoke else 384, "hands": all_hands},
              "dense": {"hazard": 0.25, "maps": 6 if smoke else 256, "hands": all_hands},
              "sparse": {"hazard": 0.08, "maps": 6 if smoke else 256, "hands": all_hands}}
    endpoints = []
    for arm in ("main", "input_only", "plain"):
        for eid, suite in (("P1", "standard"), ("P2", "dense")):
            endpoints.append({"id": f"{eid}-{arm}", "role": "co-primary", "suite": suite, "metric": "coverage_auc",
                              "first": f"learned:{arm}", "second": "hand-best", "low_pct": 1.25,
                              "min_difference": 0.03, "min_low": 0.01, "min_seeds_fraction": 0.75})
        endpoints.append({"id": f"S1-{arm}", "role": "non-inferiority", "suite": "sparse", "metric": "coverage_auc",
                          "first": f"learned:{arm}", "second": "hand-best", "low_pct": 2.5, "min_low": -0.01})
    endpoints += [
        {"id": "A1", "role": "learning vs its own advice rule", "suite": "standard", "metric": "coverage_auc",
         "first": "learned:main", "second": "hand-advice", "min_low": 0.0},
        {"id": "A2", "role": "learning vs its own advice rule", "suite": "dense", "metric": "coverage_auc",
         "first": "learned:main", "second": "hand-advice", "min_low": 0.0},
        {"id": "A3", "role": "report", "suite": "sparse", "metric": "coverage_auc", "first": "learned:main", "second": "hand-advice"},
        {"id": "C1", "role": "report: sampled untrained network", "suite": "standard", "metric": "coverage_auc",
         "first": "learned:main", "second": "untrained:main"},
        {"id": "C2", "role": "report: action-frequency copy", "suite": "standard", "metric": "coverage_auc",
         "first": "learned:main", "second": "freq:main"},
        {"id": "R1", "role": "credit assignment", "suite": "standard", "metric": "coverage_auc", "first": "learned:main", "second": "learned:per_rover"},
        {"id": "R2", "role": "credit assignment", "suite": "dense", "metric": "coverage_auc", "first": "learned:main", "second": "learned:per_rover"},
        {"id": "R3", "role": "report", "suite": "standard", "metric": "coverage_auc", "first": "learned:per_rover", "second": "hand-best"},
    ]
    for arm in ("main", "input_only", "plain"):
        for suite in ("standard", "dense", "sparse"):
            endpoints.append({"id": f"T-{arm}-{suite}", "role": "report: vs standard-tuned rule", "suite": suite,
                              "metric": "coverage_auc", "first": f"learned:{arm}", "second": "hand-std"})
    endpoints += [{"id": f"H-{h}", "role": "report: older baselines", "suite": "standard", "metric": "coverage_auc",
                   "first": "learned:main", "second": f"hand-{h}"} for h in ("full", "adaptive019")]
    endpoints += [{"id": f"B-{m}", "role": "behaviour", "suite": "standard", "metric": m, "first": "learned:main",
                   "second": "hand-std"} for m in ("coverage", "seen", "overlap", "relay_cells", "sends", "poi_coverage")]
    now = time.time()
    round_ = math.floor((now + 600 - DRAND_GENESIS) / DRAND_PERIOD) + 1
    plan = {
        "study": "learning-advantage confirmation",
        "question": "In the proposal's 512-tick mission, with the same information and action set and no "
                    "territories, roles or routes, does MAPPO deliver substantially more of the map to the lander "
                    "than the best declared hand rule on each terrain type?",
        "mission": {"side": 64, "team_size": 3, "horizon": 512, "radio": "original broadcast action",
                    "actions": "all physically valid actions, for learned and hand controllers alike"},
        "learned": learned,
        "controls": ["main"],
        "hands": {k: {"path": v, "sha256": sha_norm(Path(v) / "selected.json")} for k, v in hands.items()},
        "suites": suites,
        "endpoints": endpoints,
        "decision": {
            "sequence": ["main", "input_only", "plain"],
            "co_primary": ["P1", "P2"],
            "non_inferiority": ["S1"],
            "required_controls": {"main": ["A1", "A2"]},
            "other_primary_min_low": -0.01,
            "tie_band": 0.01,
            "text": "Arms are tested in the fixed order main, input_only, plain; testing stops at the first arm that "
                    "is not substantial, and the headline is the least-assisted substantial arm. An arm is "
                    "substantial if P1 (standard) or P2 (dense) has point >= +3.0 points, Bonferroni lower bound "
                    "(1.25th percentile) >= +1.0 and >= 75% of seeds above the hand mean, against the best declared "
                    "hand rule on that suite chosen on the confirmation maps themselves; both co-primary lower "
                    "bounds > -1.0; S1 (sparse) lower bound > -1.0; and for main, A1 and A2 (main minus its own "
                    "advice rule) lower bounds > 0.",
        },
        "beacon": {"service": "drand mainnet (League of Entropy)", "chain": DRAND_CHAIN, "round": round_,
                   "round_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                   time.gmtime(DRAND_GENESIS + (round_ - 1) * DRAND_PERIOD))},
        "bootstrap": 200 if smoke else 10000,
        "code_sha256": {f: sha_norm(f) for f in CODE},
        "development_ledger": {"path": "results/advantage/dev/log.csv", "sha256": sha_norm("results/advantage/dev/log.csv")},
        "smoke": smoke,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: plan[k] for k in ("learned", "beacon", "decision")}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=os.environ.get("CONFIRM_OUT", "results/advantage/confirm"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    build(a.out, a.smoke)
