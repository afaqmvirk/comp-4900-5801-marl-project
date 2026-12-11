"""Frozen study of the proposal's experiments that the earlier confirmation did not run.

See PROPOSAL_STUDY_PROTOCOL.md. Workflow (same safeguards as lunar.confirm2):
1. `build` writes results/proposal/study/protocol.json; it is committed. `prepare --commit H` accepts only the
   commit that first added it, refuses to run twice, and derives test-map splits, learner seeds and the per-map
   action draw from SHA-256(H, drand randomness of the round named in the protocol).
2. `train-all` trains every arm. 3. `evaluate-all` (CPU) and `evaluate-gpu` (CNN arm) score every arm and hand rule
   in every declared setting. 4. `analyze` computes every pre-declared contrast and checks the proposal's predictions.
Every subcommand verifies the frozen code and input hashes first (line endings normalized).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import numpy as np

OUT = Path(os.environ.get("PROPOSAL_OUT", "results/proposal/study"))
SMOKE = bool(os.environ.get("PROPOSAL_SMOKE"))
PROTOCOL_PATH = "research/results/proposal/study/protocol.json"
CPU_PY = ".venv/Scripts/python.exe"
GPU_PY = ".venv-cuda/Scripts/python.exe"
METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction",
           "seen", "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage")
DRAND_CHAIN = "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce"
DRAND_GENESIS, DRAND_PERIOD = 1595431050, 30
STEPS = 8388608
POOL32 = "results/proposal/pools"
CODE = ["lunar/proposal_study.py", "lunar/proposal_train.py", "lunar/advised.py", "lunar/advised2.py",
        "lunar/mapnet.py", "lunar/env_maps.py", "lunar/env_coord.py", "lunar/learn.py", "lunar/recurrent.py",
        "lunar/evaluate.py", "lunar/env.py", "lunar/maps.py", "lunar/advantage.py", "lunar/hand_coord.py",
        "native/sim.cpp", "native/sim.hpp", "native/features.cpp", "native/features.hpp", "native/bridge.cpp",
        "native/coord.cpp", "native/coord.hpp", "native/bridge_coord.cpp", "native/bridge_maps.cpp"]
INPUTS = ["results/proposal/relay_q.json", "results/proposal/pools/train32.npz", "results/proposal/pools/val32.npz",
          "results/advantage/hand/coordW512-final/selected.json", "data/train64.npz", "data/val64.npz"]


def sha_norm(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".cpp", ".hpp", ".json", ".md", ".csv", ".txt"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def plan():
    return json.loads((OUT / "protocol.json").read_text())


def derived():
    return json.loads((OUT / "derived.json").read_text())


def run_dir(arm, seed):
    return OUT / "runs" / arm / str(seed)


# ---------------------------------------------------------------------------------------------- protocol
def build(smoke=False):
    s = 1 if smoke else 5
    steps = 16384 if smoke else STEPS
    ev = 16384 if smoke else 524288
    big = ["--train-pool", "data/train64.npz", "--val-pool", "data/val64.npz"]
    small = ["--train-pool", f"{POOL32}/train32.npz", "--val-pool", f"{POOL32}/val32.npz"]
    common = ["--steps", str(steps), "--eval-every", str(ev)]
    learn = ["--steps", str(steps), "--eval-every", str(ev), "--batch", "64", "--rollout", "32", "--minibatch", "1024",
             "--horizon", "512"]
    F = ["std64", "dense64", "sparse64", "grid48", "grid80", "team2", "team4", "team5"]
    arms = {
        "F-full": {"trainer": "proposal_train", "args": ["--variant", "full", *big, *common], "settings": F + ["listen_blackout", "listen_nopeer"],
                   "description": "the proposal's method: MAPPO, per-rover difference credit + potential shaping"},
        "F-shared": {"trainer": "proposal_train", "args": ["--variant", "shared", *big, *common], "settings": F + ["listen_blackout", "listen_nopeer"],
                     "description": "baseline recommended by the feedback: MAPPO on the full shared team reward"},
        "F-flat": {"trainer": "proposal_train", "args": ["--variant", "flat", *big, *common], "settings": F,
                   "description": "the proposal's original flat-reward baseline (one point per delivered cell)"},
        "F-lander": {"trainer": "proposal_train", "args": ["--variant", "full", "--comm", "lander_only", *big, *common], "settings": F,
                     "comm": "lander_only", "description": "the proposal's method with lander-only communication"},
        "F-cnn": {"trainer": "mapnet", "args": ["--variant", "full", "--no-coord-vote", "--device", "cuda", *common], "settings": F,
                  "description": "the proposal's method with the proposal's CNN actor (17x17 crop + 16x16 whole-map view)"},
        "S-full": {"trainer": "proposal_train", "args": ["--variant", "full", *small, *common], "settings": ["std32"],
                   "description": "32x32: difference credit + shaping"},
        "S-shared": {"trainer": "proposal_train", "args": ["--variant", "shared", *small, *common], "settings": ["std32"],
                     "description": "32x32: shared team reward (difference off, shaping off)"},
        "S-difference": {"trainer": "proposal_train", "args": ["--variant", "difference", *small, *common], "settings": ["std32"],
                         "description": "32x32: difference credit only (no shaping)"},
        "S-shaping": {"trainer": "proposal_train", "args": ["--variant", "shaping", *small, *common], "settings": ["std32"],
                      "description": "32x32: shaping only (no difference credit, w = 0)"},
        "S-flat": {"trainer": "proposal_train", "args": ["--variant", "flat", *small, *common], "settings": ["std32"],
                   "description": "32x32: flat reward"},
        "S-ippo": {"trainer": "proposal_train", "args": ["--variant", "ippo", *small, *common], "settings": ["std32"],
                   "description": "32x32: the proposal's method without the centralized critic (IPPO)"},
        "S-auto": {"trainer": "proposal_train", "args": ["--variant", "full", "--comm", "auto", *small, *common], "settings": ["std32"],
                   "comm": "auto", "description": "32x32: automatic free sending to every reachable agent every step"},
        "S-prim": {"trainer": "learn", "args": ["--variant", "full", "--train-pool", f"{POOL32}/train32.npz", "--val-pool",
                                                 f"{POOL32}/val32.npz", *learn], "settings": ["std32"],
                   "description": "32x32, original trainer: internal-map features, primitive actions"},
        "S-gru": {"trainer": "learn", "args": ["--variant", "recurrent", "--train-pool", f"{POOL32}/train32.npz", "--val-pool",
                                                f"{POOL32}/val32.npz", *learn], "settings": ["std32"],
                  "description": "32x32, original trainer: local view + recurrent memory instead of the internal map"},
    }
    for a in arms.values():
        a["seeds"] = s
    relay = json.loads(Path("results/proposal/relay_q.json").read_text())
    hands = {"relay64": {"kind": "relay", "q": relay["relay64"]["selected_q"], "settings": F,
                         "description": "the proposal's handwritten relay strategy, Q tuned on val64"},
             "relay32": {"kind": "relay", "q": relay["relay32"]["selected_q"], "settings": ["std32"],
                         "description": "the same strategy, Q tuned on val32"},
             "best64": {"kind": "coord", "spec": "results/advantage/hand/coordW512-final/selected.json", "settings": F,
                        "description": "strongest hand rule from the learning-advantage study (reference)"},
             "best32": {"kind": "coord", "spec": "results/advantage/hand/coordW512-final/selected.json", "settings": ["std32"],
                        "description": "the same rule on 32x32 maps (not re-tuned; reference)"}}
    n = (lambda k: 6) if smoke else (lambda k: k)
    suites = {"std64": {"side": 64, "hazard": .15, "maps": n(256)}, "dense64": {"side": 64, "hazard": .25, "maps": n(128)},
              "sparse64": {"side": 64, "hazard": .08, "maps": n(128)}, "grid48": {"side": 48, "hazard": .15, "maps": n(128)},
              "grid80": {"side": 80, "hazard": .15, "maps": n(128)}, "std32": {"side": 32, "hazard": .15, "maps": n(256)}}
    m = 6 if smoke else 128
    settings = {"std64": {"suite": "std64", "team": 3}, "dense64": {"suite": "dense64", "team": 3},
                "sparse64": {"suite": "sparse64", "team": 3}, "grid48": {"suite": "grid48", "team": 3},
                "grid80": {"suite": "grid80", "team": 3}, "std32": {"suite": "std32", "team": 3},
                "team2": {"suite": "std64", "team": 2, "maps": m}, "team4": {"suite": "std64", "team": 4, "maps": m},
                "team5": {"suite": "std64", "team": 5, "maps": m},
                "listen_blackout": {"suite": "std64", "team": 3, "maps": m, "blackout": True},
                "listen_nopeer": {"suite": "std64", "team": 3, "maps": m, "comm": "lander_only"}}

    def c(cid, setting, first, second, metric="coverage_auc", predict=None, note=""):
        return {"id": cid, "setting": setting, "first": first, "second": second, "metric": metric,
                "predicted_sign": predict, "note": note}
    contrasts = []
    for metric, sign_full_vs_base in (("coverage_auc", 1), ("coverage", 1), ("poi_time", -1), ("overlap", -1),
                                      ("useful_send_fraction", 1)):
        contrasts += [c(f"M1-{metric}", "std64", "F-full", "F-shared", metric, sign_full_vs_base, "research question vs feedback's baseline"),
                      c(f"M2-{metric}", "std64", "F-full", "F-flat", metric, sign_full_vs_base, "vs the proposal's flat baseline")]
    contrasts += [c("M3", "std64", "F-full", "hand:relay64", predict=1, note="vs the proposal's handwritten relay strategy"),
                  c("M4", "std64", "F-full", "F-lander", predict=1, note="does relaying between rovers add?"),
                  c("M4-relay", "std64", "F-full", "F-lander", "relay_cells", 1),
                  c("M5", "std64", "F-cnn", "F-full", note="the proposal's CNN actor vs the pooled MLP actor"),
                  c("M6", "std64", "F-cnn", "hand:relay64", predict=1),
                  c("M7", "std64", "F-shared", "hand:relay64"), c("M8", "std64", "F-flat", "hand:relay64"),
                  c("M9", "std64", "F-full", "hand:best64", note="reference: strongest hand rule found")]
    for metric, sign in (("complete", 1), ("steps", -1), ("coverage_auc", 1)):
        contrasts += [c(f"S1-{metric}", "std32", "S-full", "S-shared", metric, sign, "completion time on a grid where maps finish"),
                      c(f"S2-{metric}", "std32", "S-full", "S-flat", metric, sign),
                      c(f"S7-{metric}", "std32", "S-full", "hand:relay32", metric, sign, "vs the handwritten relay strategy"),
                      c(f"S4-{metric}", "std32", "S-full", "S-ippo", metric, sign, "centralized critic"),
                      c(f"S6-{metric}", "std32", "S-prim", "S-gru", metric, sign, "internal map vs local view + recurrent memory"),
                      c(f"S5-{metric}", "std32", "S-auto", "S-full", metric, None, "upper bound of free automatic sending"),
                      c(f"S8-{metric}", "std32", "S-full", "hand:best32", metric, None, "reference")]
    contrasts += [c("S4-useful", "std32", "S-full", "S-ippo", "useful_send_fraction", 1),
                  c("S9-overlap", "std32", "S-full", "S-shaping", "overlap", -1, "no difference reward -> higher overlap")]
    for setting in ("dense64", "sparse64", "grid48", "grid80", "team2", "team4", "team5"):
        contrasts += [c(f"G-{setting}-relay", setting, "F-full", "hand:relay64", predict=1),
                      c(f"G-{setting}-shared", setting, "F-full", "F-shared", predict=1),
                      c(f"G-{setting}-cnn", setting, "F-cnn", "F-full"),
                      c(f"G-{setting}-best", setting, "F-full", "hand:best64")]
    for arm in ("F-full", "F-shared"):
        contrasts += [c(f"L-{arm}-blackout", None, f"{arm}@std64", f"{arm}@listen_blackout", predict=1,
                        note="listening effect: received maps hidden from the actor, relays still flow"),
                      c(f"L-{arm}-nopeer", None, f"{arm}@std64", f"{arm}@listen_nopeer", predict=1,
                        note="relays disabled at test time")]
    factorial = {"id": "FACT", "setting": "std32", "arms": {"full": "S-full", "difference": "S-difference",
                                                              "shaping": "S-shaping", "shared": "S-shared"},
                 "metrics": ["coverage_auc", "complete", "steps", "overlap"]}
    now = time.time()
    round_ = math.floor((now + 600 - DRAND_GENESIS) / DRAND_PERIOD) + 1
    protocol = {"study": "proposal-completion study", "smoke": smoke, "arms": arms, "hands": hands, "suites": suites,
                "settings": settings, "contrasts": contrasts, "factorial": factorial, "horizon": 512, "bootstrap": 200 if smoke else 10000,
                "beacon": {"service": "drand mainnet", "chain": DRAND_CHAIN, "round": round_,
                           "round_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(DRAND_GENESIS + (round_ - 1) * DRAND_PERIOD))},
                "code_sha256": {f: sha_norm(f) for f in CODE}, "input_sha256": {f: sha_norm(f) for f in INPUTS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"protocol written: {len(arms)} arms, {len(contrasts)} contrasts, beacon round {round_} at {protocol['beacon']['round_time_utc']}")


def verify():
    p = plan()
    bad = [f for f, h in {**p["code_sha256"], **p["input_sha256"]}.items() if sha_norm(f) != h]
    if bad:
        raise RuntimeError(f"Frozen inputs changed since the protocol was written: {bad}")


def prepare(commit, beacon_override=None):
    from .advantage import make_suites
    verify()
    if (OUT / "derived.json").exists() or any((OUT / "maps").glob("*.npz")):
        raise FileExistsError("prepare runs exactly once")
    p = plan()
    full = git("rev-parse", commit)
    if SMOKE:
        randomness = beacon_override or "00" * 32
    else:
        first = git("log", "--diff-filter=A", "--format=%H", "--", f":(top){PROTOCOL_PATH}").splitlines()
        if not first or first[-1] != full:
            raise ValueError(f"{full} is not the commit that first added the protocol ({first[-1:] or 'none'})")
        if json.loads(git("show", f"{full}:{PROTOCOL_PATH}")) != p:
            raise ValueError("protocol.json differs from the freezing commit")
        url = f"https://api.drand.sh/{p['beacon']['chain']}/public/{p['beacon']['round']}"
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.loads(r.read().decode())
        if int(data["round"]) != int(p["beacon"]["round"]):
            raise ValueError("beacon round mismatch")
        randomness = data["randomness"]
    base = hashlib.sha256(f"proposal-study:{full}:{randomness}".encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
    splits = {name: int(rng.integers(10 ** 6, 10 ** 9)) for name in p["suites"]}
    seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
             for arm, a in p["arms"].items()}
    draw = int(rng.integers(10 ** 6, 10 ** 9))
    info = {}
    for side in sorted({s["side"] for s in p["suites"].values()}):
        group = {n: (s["hazard"], splits[n], s["maps"]) for n, s in p["suites"].items() if s["side"] == side}
        info.update(make_suites(group, OUT / "maps", side=side))
    out = {"commit": full, "commit_time": git("show", "-s", "--format=%cI", full),
           "beacon": {**p["beacon"], "randomness": randomness}, "splits": splits, "seeds": seeds, "draw_seed": draw, "maps": info}
    (OUT / "derived.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("commit", "splits", "draw_seed")}, indent=2))


# ---------------------------------------------------------------------------------------------- training
def is_done(arm, seed):
    d = run_dir(arm, seed)
    if (d / "complete.json").exists():
        return True
    val = d / "validation.csv"
    if (d / "best.pt").exists() and val.exists():
        rows = list(csv.DictReader(val.open()))
        want = int(plan()["arms"][arm]["args"][plan()["arms"][arm]["args"].index("--steps") + 1])
        return bool(rows) and int(rows[-1]["steps"]) >= want
    return False


def command(arm, seed):
    a = plan()["arms"][arm]
    mod = {"proposal_train": "lunar.proposal_train", "mapnet": "lunar.mapnet", "learn": "lunar.learn"}[a["trainer"]]
    py = str(Path(GPU_PY if a["trainer"] == "mapnet" else CPU_PY).resolve())
    return [py, "-m", mod, "--output", str(run_dir(arm, seed)), "--seed", str(seed), *a["args"]]


def train_all(cpu_workers, gpu_workers):
    verify()
    p, d = plan(), derived()
    todo = [(a, s) for a in p["arms"] for s in d["seeds"][a] if not is_done(a, s)]
    for a, s in todo:
        if run_dir(a, s).exists():
            raise FileExistsError(f"Partial run at {run_dir(a, s)}")
    # Longest jobs first: CNN on the GPU, then 64x64 arms, then 32x32 arms.
    order = {"mapnet": 0, "proposal_train": 1, "learn": 2}
    todo.sort(key=lambda t: (order[p["arms"][t[0]]["trainer"]], not t[0].startswith("F-")))
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    running = []
    for arm, seed in todo:
        gpu = p["arms"][arm]["trainer"] == "mapnet"
        while True:
            live = [(q, g) for q, g in running if q.poll() is None]
            if (gpu and sum(g for _, g in live) < gpu_workers) or (not gpu and sum(not g for _, g in live) < cpu_workers):
                break
            time.sleep(10)
        stream = open(OUT / "logs" / f"train-{arm}-{seed}.log", "w")
        running.append((subprocess.Popen(command(arm, seed), stdout=stream, stderr=subprocess.STDOUT), gpu))
    codes = [q.wait() for q, _ in running]
    failed = [t for t in todo if not is_done(*t)]
    if failed or any(codes):
        raise RuntimeError(f"Training failed for {failed}")


# ---------------------------------------------------------------------------------------------- evaluation
def setting_maps(setting):
    s = plan()["settings"][setting]
    maps = np.load(OUT / "maps" / f"{s['suite']}.npz")["maps"]
    count = s.get("maps", len(maps))
    return s, maps[:count], OUT / "maps" / f"{s['suite']}.npz"


def env_args(setting, arm=None):
    s = plan()["settings"][setting]
    comm = s.get("comm") or (plan()["arms"][arm].get("comm", "broadcast") if arm else "broadcast")
    if arm and plan()["arms"][arm].get("comm") in ("lander_only", "auto") and "comm" not in s:
        comm = plan()["arms"][arm]["comm"]
    return {"team_size": s["team"], "peer": comm != "lander_only", "auto_send": comm == "auto",
            "blackout": bool(s.get("blackout", False))}


def run_hand(setting, hand):
    from .evaluate import uniforms_for  # noqa: F401  (hands are deterministic)
    s, maps, _ = setting_maps(setting)
    h = plan()["hands"][hand]
    kw = env_args(setting)
    rows = []
    for start in range(0, len(maps), 64):
        chunk = maps[start:start + 64]
        if h["kind"] == "relay":
            from .env import BatchEnv
            with BatchEnv(len(chunk), horizon=plan()["horizon"], **kw) as env:
                env.reset(chunk)
                final = env.run_heuristic(int(h["q"]))
        else:
            from .env_coord import CoordBatchEnv
            from .hand_coord import params
            prm = params(json.loads(Path(h["spec"]).read_text())["winner"])
            with CoordBatchEnv(len(chunk), horizon=plan()["horizon"], **kw) as env:
                env.reset(chunk)
                for _ in range(plan()["horizon"]):
                    _, done = env.step(env.coord(prm))
                    if done.all():
                        break
                final = env.metrics()
        rows += [{"map": start + i, **{k: float(final[k][i]) for k in METRICS}} for i in range(len(chunk))]
    return rows


def run_learned(setting, arm, seed, device="cpu"):
    s, maps, pool = setting_maps(setting)
    trainer = plan()["arms"][arm]["trainer"]
    kw = env_args(setting, arm)
    draw = derived()["draw_seed"]
    ckpt = run_dir(arm, seed) / "best.pt"
    if trainer == "proposal_train":
        from .advised import load
        from .proposal_train import evaluate
        rows = evaluate(maps, load(ckpt)[0], horizon=plan()["horizon"], seed=draw, kwargs=kw)
    elif trainer == "mapnet":
        from .mapnet import evaluate, load
        rows = evaluate(maps, load(ckpt, device)[0], None, horizon=plan()["horizon"], seed=draw, kwargs=kw)
    else:
        from .evaluate import evaluate
        rows = evaluate(pool, ckpt, "learned", n=kw["team_size"], horizon=plan()["horizon"], peer=kw["peer"],
                        auto_send=kw["auto_send"], blackout=kw["blackout"], seed=draw, batch=64,
                        only=list(range(len(maps))))
    return [{"map": i, **{k: float(r[k]) for k in METRICS}} for i, r in enumerate(rows)]


def episode_path(setting, name):
    return OUT / "episodes" / setting / f"{name}.csv"


def evaluate_job(job):
    import torch
    torch.set_num_threads(1)
    setting, kind, arm, seed, hand, device = job
    name = f"hand-{hand}" if kind == "hand" else f"{arm}-{seed}"
    out = episode_path(setting, name)
    s = plan()["settings"][setting]
    stamp = {"draw_seed": derived()["draw_seed"], "maps_sha256": sha_norm(OUT / "maps" / f"{s['suite']}.npz"),
             "setting": s, "env": env_args(setting, arm if kind != "hand" else None)}
    if kind != "hand":
        stamp["checkpoint_sha256"] = sha_norm(run_dir(arm, seed) / "best.pt")
    else:
        stamp["hand"] = plan()["hands"][hand]
    if out.exists() and json.loads(out.with_suffix(".json").read_text()) == stamp:
        return str(out)
    rows = run_hand(setting, hand) if kind == "hand" else run_learned(setting, arm, seed, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(stamp, indent=2) + "\n")
    return str(out)


def jobs(gpu):
    p, d = plan(), derived()
    work = []
    for arm, a in p["arms"].items():
        if (a["trainer"] == "mapnet") != gpu:
            continue
        for setting in a["settings"]:
            work += [(setting, "learned", arm, s, None, "cuda" if gpu else "cpu") for s in d["seeds"][arm]]
    if not gpu:
        for hand, h in p["hands"].items():
            work += [(setting, "hand", None, None, hand, "cpu") for setting in h["settings"]]
    return work


def evaluate_all(workers, gpu=False):
    verify()
    p, d = plan(), derived()
    missing = [(a, s) for a in p["arms"] for s in d["seeds"][a]
               if ((p["arms"][a]["trainer"] == "mapnet") == gpu) and not is_done(a, s)]
    if missing:
        raise FileNotFoundError(f"unfinished training runs: {missing[:3]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(evaluate_job, jobs(gpu), chunksize=1):
            print(path, flush=True)


# ---------------------------------------------------------------------------------------------- analysis
def read(setting, name, metric):
    path = episode_path(setting, name)
    stamp = json.loads(path.with_suffix(".json").read_text())
    if stamp["draw_seed"] != derived()["draw_seed"]:
        raise ValueError(f"{path} used another draw")
    with path.open(newline="") as f:
        return np.array([float(r[metric]) for r in csv.DictReader(f)])


def table(setting, ref, metric):
    """ref: 'hand:<name>', '<arm>' (in this setting) or '<arm>@<setting>'."""
    if "@" in ref:
        ref, setting = ref.split("@")
    if ref.startswith("hand:"):
        return read(setting, f"hand-{ref[5:]}", metric)[None, :]
    return np.stack([read(setting, f"{ref}-{s}", metric) for s in derived()["seeds"][ref]])


def bootstrap(fn, arrays, rng, boot):
    n_maps = arrays[0].shape[1]
    draws = np.empty(boot)
    for i in range(boot):
        maps = rng.integers(0, n_maps, n_maps)
        resampled = [a[rng.integers(0, len(a), len(a))][:, maps] if len(a) > 1 else a[:, maps] for a in arrays]
        draws[i] = fn(*[r.mean() for r in resampled])
    return draws


def summarize(point, draws, predicted, scale):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    held = None if predicted is None else bool((lo > 0) if predicted > 0 else (hi < 0))
    against = None if predicted is None else bool((hi < 0) if predicted > 0 else (lo > 0))
    return {"difference": scale * point, "low95": scale * lo, "high95": scale * hi, "predicted_sign": predicted,
            "prediction_held": held, "prediction_contradicted": against}


def analyze():
    verify()
    p = plan()
    rng = np.random.default_rng(derived()["draw_seed"])
    rows = []
    for ct in p["contrasts"]:
        a, b = table(ct["setting"], ct["first"], ct["metric"]), table(ct["setting"], ct["second"], ct["metric"])
        # Listening settings reuse the first maps of std64, so pair on the shared prefix.
        n = min(a.shape[1], b.shape[1])
        a, b = a[:, :n], b[:, :n]
        scale = 1 if ct["metric"] in ("steps", "poi_time", "relay_cells", "sends") else 100
        draws = bootstrap(lambda x, y: x - y, [a, b], rng, p["bootstrap"])
        r = summarize(a.mean() - b.mean(), draws, ct["predicted_sign"], scale)
        r.update({"first_mean": scale * a.mean(), "second_mean": scale * b.mean(),
                  "seeds_ahead": int((a.mean(1) > b.mean()).sum()) if len(a) > 1 else None, "seeds": len(a)})
        rows.append({**ct, **r})
    fact = p["factorial"]
    fr = []
    for metric in fact["metrics"]:
        arr = {k: table(fact["setting"], v, metric) for k, v in fact["arms"].items()}
        scale = 1 if metric == "steps" else 100
        effects = {"difference main effect": lambda f, d, s, h: ((f + d) - (s + h)) / 2,
                   "shaping main effect": lambda f, d, s, h: ((f + s) - (d + h)) / 2,
                   "interaction": lambda f, d, s, h: (f - d) - (s - h)}
        order = [arr["full"], arr["difference"], arr["shaping"], arr["shared"]]
        for name, fn in effects.items():
            point = fn(*[x.mean() for x in order])
            fr.append({"metric": metric, "effect": name, **summarize(point, bootstrap(fn, order, rng, p["bootstrap"]), None, scale)})
    curves = {}
    for arm in p["arms"]:
        finals = []
        for s in derived()["seeds"][arm]:
            with (run_dir(arm, s) / "validation.csv").open() as f:
                v = list(csv.DictReader(f))
            finals.append([float(x["coverage_auc"]) for x in v])
        L = min(len(x) for x in finals)
        arr = 100 * np.array([x[:L] for x in finals])
        curves[arm] = {"mean": arr.mean(0).round(2).tolist(), "sd": arr.std(0).round(2).tolist()}
    means = {}
    for setting in p["settings"]:
        names = [f"hand:{h}" for h, x in p["hands"].items() if setting in x["settings"]]
        names += [a for a, x in p["arms"].items() if setting in x["settings"]]
        means[setting] = {n: {m: float(table(setting, n, m).mean()) for m in ("coverage_auc", "coverage", "complete", "steps",
                                                                            "poi_time", "overlap", "useful_send_fraction",
                                                                            "relay_cells", "sends")} for n in names}
        for n in names:
            if not n.startswith("hand:"):
                sm = table(setting, n, "coverage_auc").mean(1)
                means[setting][n]["seed_sd_area"] = float(100 * sm.std())
    result = {"protocol_sha256": sha_norm(OUT / "protocol.json"), "derived_sha256": sha_norm(OUT / "derived.json"),
              "contrasts": rows, "factorial": fr, "validation_curves": curves, "means": means}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in rows:
        flag = "" if r["predicted_sign"] is None else ("HELD" if r["prediction_held"] else ("CONTRADICTED" if r["prediction_contradicted"] else "not shown"))
        print(f"{r['id']:28} {r['first']:22} - {r['second']:16} {r['metric']:21} {r['difference']:+9.2f} "
              f"[{r['low95']:+.2f}, {r['high95']:+.2f}] {flag}")
    for r in fr:
        print(f"FACT {r['metric']:13} {r['effect']:24} {r['difference']:+8.2f} [{r['low95']:+.2f}, {r['high95']:+.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--smoke", action="store_true")
    pr = sub.add_parser("prepare")
    pr.add_argument("--commit", required=True)
    pr.add_argument("--beacon-override")
    tr = sub.add_parser("train-all")
    tr.add_argument("--cpu-workers", type=int, default=15)
    tr.add_argument("--gpu-workers", type=int, default=5)
    ev = sub.add_parser("evaluate-all")
    ev.add_argument("--workers", type=int, default=18)
    eg = sub.add_parser("evaluate-gpu")
    eg.add_argument("--workers", type=int, default=5)
    sub.add_parser("analyze")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.action == "build":
        return build(a.smoke)
    if a.action == "prepare":
        if a.beacon_override and not SMOKE:
            raise SystemExit("--beacon-override is for smoke tests only")
        return prepare(a.commit, a.beacon_override)
    if a.action == "train-all":
        return train_all(a.cpu_workers, a.gpu_workers)
    if a.action == "evaluate-all":
        return evaluate_all(a.workers)
    if a.action == "evaluate-gpu":
        return evaluate_all(a.workers, gpu=True)
    if a.action == "verify":
        verify()
        return print("frozen inputs verified")
    return analyze()


if __name__ == "__main__":
    main()
