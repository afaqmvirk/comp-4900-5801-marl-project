"""Fair re-test: planner-guided MAPPO under two rewards against the best hand rule.

Every controller runs in the same mission (64x64, three rovers, broadcast action, original radio),
sees the same observation (the rover's own map features plus three frontier-planner suggestions),
starts from the same launch cells and has no assigned territory or route. See FAIR_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

OUT = Path(os.environ.get("FAIR_OUT", "results/fair"))
SEEDS = tuple(range(301, 311))
VARIANTS = ("full", "shared")
Q = 32
HORIZON, LONG = 512, 2048
DRAW = 774411
SUITES = {"standard": (.15, 97001, 256), "dense": (.25, 97002, 256)}
HAND = {HORIZON: Path("results/decision/baselines_short"), LONG: Path("results/decision/baselines")}
BASE = ("hand", "frontier", "prior")
METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "sends", "relay_cells")
BOOT = 10000
STUDY = os.environ.get("FAIR_STUDY", "1m")
STEPS = 1048576
EARLY = None
if STUDY == "long":
    OUT = Path(os.environ.get("FAIR_OUT", "results/fair-long"))
    STEPS, DRAW = 4194304, 774412
    SUITES = {"standard": (.15, 97003, 256), "dense": (.25, 97004, 256)}
    EARLY = Path("results/fair/runs")
if os.environ.get("FAIR_SMOKE"):
    SEEDS, BOOT = (301,), 200
    SUITES = {k: (d, s, 16) for k, (d, s, _) in SUITES.items()}

PLAN = {
    "question": "With identical observations, actions, radio, launch cells and deadline, and no assigned "
                "territories or routes, does learned control beat the best tuned hand rule, and does the "
                "proposal's per-rover reward beat a shared team reward?",
    "mission": {"side": 64, "team_size": 3, "horizon": HORIZON, "radio": "original broadcast action",
                "observation": "96 own-map features plus votes from frontier planners Q=4, Q=32, Q=128",
                "motor_actions": "restricted to planner-suggested moves for every controller; broadcast "
                                 "whenever a recipient is reachable"},
    "learned_arms": {"full": "MAPPO, 0.25 team + 0.75 deletion credit + potential shaping",
                     "shared": "MAPPO, team reward only"},
    "training": "lunar.hybrid guided actor, 1,048,576 joint steps, data/train64.npz, checkpoint chosen by "
                "mean validation coverage_auc on data/val64.npz (48 maps)",
    "seeds": list(SEEDS),
    "hand_rule": "Winner of all 164 hand candidates on the same 48 val64 maps, selected before this study: "
                 "results/decision/baselines_short (512 ticks) and results/decision/baselines (2,048 ticks)",
    "controls": {"frontier": "Q=32 frontier planner alone", "prior": "untrained guided actor (planner prior)",
                 "freq": "action frequencies of each trained seed on val64, no state dependence"},
    "decomposition": {"move": "learned motors + hand broadcast rule", "send": "hand motors + learned broadcasts"},
    "suites": {k: {"hazard_share": v[0], "split": v[1], "maps": v[2]} for k, v in SUITES.items()},
    "map_rng": "SeedSequence([58014900, split]) in lunar.maps.make_map; any map seen in data/ or results/ is skipped",
    "draw_seed": DRAW,
    "primary_endpoint": "coverage_auc on the standard suite at 512 ticks",
    "primary_contrasts": [["full", "hand"], ["shared", "hand"], ["full", "shared"]],
    "secondary": ["coverage_auc on the dense suite", "completion and steps at 2,048 ticks, standard suite",
                  "controls and decomposition at 512 ticks"],
    "inference": "Per-map paired difference, learned arms averaged over seeds. 95% percentile interval from a "
                 "10,000-draw bootstrap that resamples maps and seeds. Report how many seeds beat the comparator.",
    "decision_rule": "An arm wins if the whole interval is above zero, loses if below (for steps, lower is "
                     "better). Otherwise report no detectable difference, and call it a practical tie if the "
                     "interval lies within +/-1 percentage point.",
    "deviations_from_plan": "No 16x16 suite: no hand rule was tuned at that scale, and doing so would double "
                            "training. The hand rule was selected before this study rather than re-selected.",
}
if STUDY == "long":
    PLAN = {**PLAN,
        "follows": "results/fair, commit 3b1ff71. There, validation coverage was still rising at 1,048,576 steps "
                   "and the hand rule led both learned arms.",
        "question": "With four times the training, under the same fair mission, does learned control catch the "
                    "best tuned hand rule, and does the shared reward still beat the per-rover reward?",
        "training": "lunar.hybrid guided actor, 4,194,304 joint steps, data/train64.npz, checkpoint chosen by "
                    "mean validation coverage_auc on data/val64.npz (48 maps), evaluated every 131,072 steps. "
                    "Same seeds and constant learning rate, so each run repeats its 1M-step run and continues.",
        "early_arms": {"early-full": "1M-step full checkpoints from results/fair/runs",
                       "early-shared": "1M-step shared checkpoints from results/fair/runs"},
        "suites": {k: {"hazard_share": v[0], "split": v[1], "maps": v[2]} for k, v in SUITES.items()},
        "map_rng": "SeedSequence([58014900, split]) in lunar.maps.make_map; any map seen in data/ or results/, "
                   "including the first fair re-test suites, is skipped",
        "draw_seed": DRAW,
        "secondary": ["coverage_auc on the dense suite", "completion and steps at 2,048 ticks, standard suite",
                      "4M versus 1M checkpoints of each arm on the same fresh maps",
                      "controls and decomposition at 512 ticks"],
        "deviations_from_plan": "Training length is the only change to the mission, arms and hand rule. "
                                "Fresh test maps replace the first suites because those results are known.",
    }


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sealed(path, data):
    content = json.loads(json.dumps(data))
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"Frozen evidence differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def seen_maps():
    from .maps import digest
    seen = set()
    for root in (Path("data"), Path("results")):
        for path in root.rglob("*.npz"):
            if OUT in path.parents or Path("results/_scratch") in path.parents:
                continue
            try:
                with np.load(path, allow_pickle=False) as archive:
                    if "maps" in archive:
                        seen.update(digest(grid) for grid in archive["maps"])
            except (ValueError, OSError):
                continue
    return seen


def prepare():
    from .maps import digest, make_map
    sealed(OUT / "protocol.json", PLAN)
    old = seen_maps()
    info = {"previously_seen_maps": len(old)}
    for name, (density, split, count) in SUITES.items():
        path = OUT / "maps" / f"{name}.npz"
        if not path.exists():
            rng = np.random.default_rng(np.random.SeedSequence([58014900, split]))
            maps, skipped = [], 0
            while len(maps) < count:
                grid, _ = make_map(rng, 64, density)
                if grid is None:
                    continue
                if digest(grid) in old:
                    skipped += 1
                    continue
                old.add(digest(grid))
                maps.append(grid)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, maps=np.stack(maps))
        array = np.load(path)["maps"]
        info[name] = {"shape": list(array.shape), "hazard_realized": float((array == 1).mean()),
                      "sha256": sha(path)}
    hands = {}
    for horizon, folder in HAND.items():
        selection = json.loads((folder / "selected.json").read_text())
        hands[str(horizon)] = {"winner": selection["controllers"][selection["cross_family_winner"]],
                               "selected_sha256": sha(folder / "selected.json")}
    info["hand"] = hands
    sealed(OUT / "maps.json", info)
    print(json.dumps(info, indent=2))


def hand_spec(horizon):
    selection = json.loads((HAND[horizon] / "selected.json").read_text())
    return selection["controllers"][selection["cross_family_winner"]]


def run_dir(variant, seed):
    return OUT / "runs" / variant / str(seed)


def train(variant, seed, steps):
    from .guided_variant import train as guided_train
    guided_train("large", seed, run_dir(variant, seed), steps, variant)


def sample(weights, u):
    cdf = (weights / weights.sum(axis=-1, keepdims=True)).cumsum(axis=-1)
    cdf[..., -1] = 1.
    return (u[..., None] >= cdf).sum(axis=-1).astype(np.int32)


def fallback_motor(local, mask):
    """First planner-suggested motor action; the planners vote in the order Q=4, Q=32, Q=128."""
    from .env import OBS_DIM
    votes = local[..., OBS_DIM:].reshape(*mask.shape[:-1], 3, 4)[..., [1, 0, 2], :3]
    motor = np.full(mask.shape[:-1], -1, dtype=np.int32)
    for k in range(3):
        pick = votes[..., k, :].argmax(-1)
        ok = (votes[..., k, :].max(-1) > 0) & (motor < 0)
        motor[ok] = pick[ok]
    for action in (2, 0, 1):
        motor[(motor < 0) & mask[..., action]] = action
    return motor


class Learned:
    def __init__(self, path):
        import torch
        from .hybrid import load
        self.policy, self.model = load(path)
        self.torch = torch

    def probabilities(self, local, mask):
        with self.torch.no_grad():
            scores = self.policy.scores(self.torch.from_numpy(local), self.torch.from_numpy(mask))
        return scores.softmax(-1).numpy().astype(np.float64)


def frequencies(variant, seed):
    """Action frequencies of a trained seed on val64, given that the action was allowed."""
    path = run_dir(variant, seed) / "frequencies.json"
    if path.exists():
        return np.array(json.loads(path.read_text())["frequency"])
    from .hybrid import GuidedEnv
    from .evaluate import uniforms_for
    from .maps import load_pool
    learned = Learned(run_dir(variant, seed) / "best.pt")
    maps = load_pool("data/val64.npz")
    chosen, allowed = np.zeros(4), np.zeros(4)
    with GuidedEnv(len(maps), q=Q, horizon=HORIZON) as env:
        env.reset(maps)
        active = np.ones(len(maps), dtype=bool)
        for u in uniforms_for(DRAW + 1, range(len(maps)), HORIZON, 3):
            local, mask = env.local()
            actions = sample(learned.probabilities(local, mask), u)
            live = active[:, None] & np.ones_like(actions, dtype=bool)
            chosen += np.bincount(actions[live], minlength=4)
            allowed += mask[live].sum(axis=0)
            _, done = env.step(actions)
            active &= ~done
            if done.all():
                break
    frequency = (chosen / np.maximum(allowed, 1)).tolist()
    path.write_text(json.dumps({"checkpoint_sha256": sha(run_dir(variant, seed) / "best.pt"),
                                "chosen": chosen.tolist(), "allowed": allowed.tolist(),
                                "frequency": frequency}, indent=2) + "\n")
    return np.array(frequency)


def episode(env, method, u_stream, horizon, learned=None, freq=None):
    from .decision_baselines import BaselineController
    hand = BaselineController(env, hand_spec(horizon)) if method in ("hand", "move", "send") else None
    for u in u_stream:
        if method == "frontier":
            actions = env.heuristic(Q)
        elif method == "hand":
            actions = hand.actions(u)
        else:
            local, mask = env.local()
            if method == "prior":
                from .env import OBS_DIM
                from .hybrid import PRIOR
                nominal = local[..., OBS_DIM+4:OBS_DIM+8].astype(np.float64)
                actions = sample(mask * np.exp(nominal * PRIOR), u)
            elif method == "freq":
                actions = sample(mask * freq, u)
            elif method in ("learned", "early"):
                actions = sample(learned.probabilities(local, mask), u)
            else:
                shared, report = hand.last_shared.copy(), hand.last_report.copy()
                hand_actions = hand.actions(u)
                probs = learned.probabilities(local, mask)
                if method == "move":
                    # Learned motor choice: the learned distribution renormalised over motor actions.
                    motors = probs * np.array([1., 1., 1., 0.])
                    empty = motors.sum(-1) <= 1e-12
                    motors[empty] = mask[empty] * np.array([1., 1., 1., 0.])
                    none = motors.sum(-1) <= 0
                    motors[none] = 1.
                    actions = sample(motors, u)
                    actions = np.where((hand_actions == 3) & mask[..., 3], 3, actions)
                    actions = np.where(none, hand_actions, actions)
                else:
                    learned_actions = sample(probs, u)
                    motor = np.where(hand_actions == 3, fallback_motor(local, mask), hand_actions)
                    actions = np.where(learned_actions == 3, 3, motor)
                sent = actions == 3
                known = local[..., 84]
                hand.last_shared = np.where(sent, known, shared)
                hand.last_report = np.where(sent, hand.t - 1, report)
            actions = actions.astype(np.int32)
        _, done = env.step(actions)
        if done.all():
            break
    return env.metrics()


def evaluate(suite, horizon, method, variant=None, seed=None):
    from .hybrid import GuidedEnv
    from .evaluate import uniforms_for, write_csv
    name = method if variant is None else f"{method}-{variant}-{seed}"
    out = OUT / "episodes" / f"{suite}-{horizon}" / f"{name}.csv"
    if out.exists():
        return out
    maps = np.load(OUT / "maps" / f"{suite}.npz")["maps"]
    if method == "early":
        learned = Learned(EARLY / variant / str(seed) / "best.pt")
    else:
        learned = Learned(run_dir(variant, seed) / "best.pt") if variant else None
    freq = frequencies(variant, seed) if method == "freq" else None
    rows = []
    for start in range(0, len(maps), 64):
        ids = range(start, min(start + 64, len(maps)))
        chunk = maps[ids.start:ids.stop]
        with GuidedEnv(len(chunk), q=Q, horizon=horizon) as env:
            env.reset(chunk)
            final = episode(env, method, uniforms_for(DRAW, ids, horizon, 3), horizon, learned, freq)
        for lane, map_id in enumerate(ids):
            rows.append({"map": map_id, **{k: float(final[k][lane]) for k in METRICS}})
    write_csv(out, rows)
    return out


def jobs():
    learned = [(v, s) for v in VARIANTS for s in SEEDS]
    work = [(suite, HORIZON, m, None, None) for suite in SUITES for m in BASE]
    work += [("standard", LONG, m, None, None) for m in BASE]
    work += [(suite, HORIZON, m, v, s) for suite in SUITES for m in ("learned", "freq", "move", "send")
             for v, s in learned]
    work += [("standard", LONG, "learned", v, s) for v, s in learned]
    if EARLY:
        work += [(suite, HORIZON, "early", v, s) for suite in SUITES for v, s in learned]
        work += [("standard", LONG, "early", v, s) for v, s in learned]
    return work


def _job(job):
    import torch
    torch.set_num_threads(1)
    return str(evaluate(*job))


def evaluate_all(workers):
    missing = [run_dir(v, s) for v in VARIANTS for s in SEEDS if not (run_dir(v, s) / "complete.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training runs are unfinished, e.g. {missing[0]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(_job, jobs()):
            print(path, flush=True)


def train_all(workers, steps):
    todo = [(v, s) for v in VARIANTS for s in SEEDS if not (run_dir(v, s) / "complete.json").exists()]
    for v, s in todo:
        if run_dir(v, s).exists():
            raise FileExistsError(f"Partial run at {run_dir(v, s)}; remove it to restart")
    log = OUT / "logs"
    log.mkdir(parents=True, exist_ok=True)
    running = []
    for v, s in todo:
        while len(running) >= workers:
            running = [p for p in running if p.poll() is None] or running
            if len(running) >= workers:
                running[0].wait()
        stream = open(log / f"train-{v}-{s}.log", "w")
        running.append(subprocess.Popen([sys.executable, "-m", "lunar.fair", "train", "--variant", v,
                                         "--seed", str(s), "--steps", str(steps)],
                                        stdout=stream, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in running]
    failed = [p for p in todo if not (run_dir(*p) / "complete.json").exists()]
    if failed or any(codes):
        raise RuntimeError(f"Training failed for {failed}")


def read(suite, horizon, name):
    with open(OUT / "episodes" / f"{suite}-{horizon}" / f"{name}.csv", newline="") as f:
        return {k: np.array([float(r[k]) for r in rows]) for rows in [list(csv.DictReader(f))]
                for k in METRICS}


def table(suite, horizon, method, variant, metric):
    return np.stack([read(suite, horizon, f"{method}-{variant}-{s}")[metric] for s in SEEDS])


def contrast(a, b, rng, tie=.01):
    """a, b: (seeds, maps) or (maps,). Mean paired difference and crossed bootstrap interval."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    diff_mean = a.mean(0).mean() - b.mean(0).mean()
    n_maps = a.shape[1]
    draws = np.empty(BOOT)
    for i in range(BOOT):
        maps = rng.integers(0, n_maps, n_maps)
        sa = rng.integers(0, len(a), len(a))
        sb = sa if len(a) == len(b) and len(a) > 1 else rng.integers(0, len(b), len(b))
        draws[i] = a[sa][:, maps].mean() - b[sb][:, maps].mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    seeds_ahead = int((a.mean(1) > b.mean()).sum()) if len(a) > 1 else None
    if lo > 0:
        verdict = "first higher"
    elif hi < 0:
        verdict = "second higher"
    elif tie and lo >= -tie and hi <= tie:
        verdict = "practical tie"
    else:
        verdict = "no detectable difference"
    return {"difference": diff_mean, "low": lo, "high": hi, "seeds_ahead": seeds_ahead, "verdict": verdict}


def analyze():
    rng = np.random.default_rng(DRAW)
    result = {"protocol_sha256": sha(OUT / "protocol.json"), "means": {}, "contrasts": []}

    def arm(suite, horizon, name, metric):
        if name in ("full", "shared"):
            return table(suite, horizon, "learned", name, metric)
        method, _, variant = name.partition("-")
        if variant:
            return table(suite, horizon, method, variant, metric)
        return read(suite, horizon, name)[metric]

    blocks = [("standard", HORIZON, "coverage_auc"), ("dense", HORIZON, "coverage_auc"),
              ("standard", LONG, "complete"), ("standard", LONG, "steps")]
    for suite, horizon, metric in blocks:
        names = ["full", "shared", *BASE]
        if EARLY:
            names += [f"early-{v}" for v in VARIANTS]
        if horizon == HORIZON:
            names += [f"{m}-{v}" for m in ("freq", "move", "send") for v in VARIANTS]
        key = f"{suite}-{horizon}-{metric}"
        result["means"][key] = {n: float(np.mean(arm(suite, horizon, n, metric))) for n in names}
        pairs = [("full", "hand"), ("shared", "hand"), ("full", "shared"),
                 ("full", "frontier"), ("full", "prior"), ("shared", "prior")]
        if EARLY:
            pairs += [(v, f"early-{v}") for v in VARIANTS] + [(f"early-{v}", "hand") for v in VARIANTS]
        if horizon == HORIZON:
            pairs += [(v, f"freq-{v}") for v in VARIANTS]
            pairs += [(f"move-{v}", "hand") for v in VARIANTS] + [(f"send-{v}", "hand") for v in VARIANTS]
        for first, second in pairs:
            row = contrast(arm(suite, horizon, first, metric), arm(suite, horizon, second, metric), rng,
                           tie=None if metric == "steps" else .01)
            result["contrasts"].append({"suite": suite, "horizon": horizon, "metric": metric,
                                        "first": first, "second": second,
                                        "primary": (suite, horizon, metric) == ("standard", HORIZON, "coverage_auc")
                                        and [first, second] in PLAN["primary_contrasts"], **row})
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in result["contrasts"]:
        flag = "*" if row["primary"] else " "
        k = 1 if row["metric"] == "steps" else 100
        print(f"{flag} {row['suite']:8} {row['horizon']:5} {row['metric']:12} {row['first']:12} vs "
              f"{row['second']:12} {k*row['difference']:+8.2f} [{k*row['low']:+.2f}, {k*row['high']:+.2f}]"
              f" seeds ahead {row['seeds_ahead']}  {row['verdict']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    tr = sub.add_parser("train")
    tr.add_argument("--variant", choices=VARIANTS, required=True)
    tr.add_argument("--seed", type=int, required=True)
    tr.add_argument("--steps", type=int, default=STEPS)
    ta = sub.add_parser("train-all")
    ta.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ta.add_argument("--steps", type=int, default=STEPS)
    ea = sub.add_parser("evaluate-all")
    ea.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    sub.add_parser("analyze")
    a = p.parse_args()
    if a.action == "prepare":
        return prepare()
    if a.action == "train":
        return train(a.variant, a.seed, a.steps)
    if a.action == "train-all":
        return train_all(a.workers, a.steps)
    if a.action == "evaluate-all":
        return evaluate_all(a.workers)
    return analyze()


if __name__ == "__main__":
    main()
