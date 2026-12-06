"""Frozen second addendum: longer training and longer missions (see PROPOSAL_ADDENDUM2_PROTOCOL.md).

1. Three times the training budget (25,165,824 steps) on the standard 512-tick missions: does per-rover credit still
   trail the shared score once both have trained longer? (L-full, L-shared)
2. Full-size missions long enough to finish: does per-rover credit finish more maps, or finish them sooner?
   (H-full, H-shared, against the two hand rules at the same length)
The long-mission length is measured before the freeze, on validation maps only (`measure-horizon`): the best hand
rule's 90th-percentile finishing tick, rounded up to a multiple of 512. Same safeguards and machinery as
lunar.addendum_study, with its own folder (results/proposal/addendum2), the main study's std64 test maps and action
draw, and learner seeds and a bootstrap seed derived from this protocol's first commit and a later drand round.
"""
from __future__ import annotations

import os

os.environ["PROPOSAL_OUT"] = os.environ.get("ADDENDUM2_OUT", "results/proposal/addendum2")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

import numpy as np  # noqa: E402

from . import proposal_study as ps  # noqa: E402

OUT = ps.OUT
assert OUT == Path(os.environ["PROPOSAL_OUT"]), "lunar.proposal_study was imported before lunar.addendum2_study"
MAIN = Path("results/proposal/study")
PROTOCOL_PATH = "research/results/proposal/addendum2/protocol.json"
CODE = ps.CODE + ["lunar/addendum2_study.py"]
LONG = 3 * ps.STEPS
EVAL = 1_048_576
BEST_SPEC = "results/advantage/hand/coordW512-final/selected.json"
FIVE = (("coverage_auc", 1), ("coverage", 1), ("poi_time", -1), ("overlap", -1), ("useful_send_fraction", 1))
TICKS = ("steps", "poi_time", "relay_cells", "sends")
MEAN_METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction")
KW3 = {"team_size": 3, "peer": True, "auto_send": False, "blackout": False}


def main_seeds():
    return json.loads((MAIN / "derived.json").read_text())["seeds"]


def hand_rows(maps, hand, horizon, kw):
    """One row per map for a hand rule at any mission length (mirrors proposal_study.run_hand)."""
    from .env import BatchEnv
    from .env_coord import CoordBatchEnv
    from .hand_coord import params
    rows = []
    for start in range(0, len(maps), 64):
        chunk = maps[start:start + 64]
        if hand["kind"] == "relay":
            with BatchEnv(len(chunk), horizon=horizon, **kw) as env:
                env.reset(chunk)
                final = env.run_heuristic(int(hand["q"]))
        else:
            prm = params(json.loads(Path(hand["spec"]).read_text())["winner"])
            with CoordBatchEnv(len(chunk), horizon=horizon, **kw) as env:
                env.reset(chunk)
                for _ in range(horizon):
                    _, done = env.step(env.coord(prm))
                    if done.all():
                        break
                final = env.metrics()
        rows += [{"map": start + i, **{k: float(final[k][i]) for k in ps.METRICS}} for i in range(len(chunk))]
    return rows


# ---------------------------------------------------------------------------------------------- protocol
CANDIDATES = (1024, 1536, 2048, 3072, 4096)


def measure_horizon():
    """The best hand rule paces its final deliveries to the deadline, so its finishing tick follows the mission
    length; what matters is whether it CAN finish. The long-mission length is the shortest candidate at which it
    finishes at least 90% of the 48 validation maps (the relay strategy is recorded for reference)."""
    from .maps import load_pool
    maps = np.asarray(load_pool("data/val64.npz"))
    q = json.loads(Path("results/proposal/relay_q.json").read_text())["relay64"]["selected_q"]
    out, horizon = {}, None
    for probe in CANDIDATES:
        out[probe] = {}
        for name, hand in (("relay64", {"kind": "relay", "q": q}), ("best64", {"kind": "coord", "spec": BEST_SPEC})):
            rows = hand_rows(maps, hand, probe, KW3)
            done = [r["steps"] for r in rows if r["complete"]]
            out[probe][name] = {"finished": len(done), "maps": len(rows),
                                "median_finish": float(np.median(done)) if done else None}
            print(f"{probe:5} ticks  {name}: finished {len(done)}/{len(rows)}"
                  f"{f', median finishing tick {np.median(done):.0f}' if done else ''}")
        if horizon is None and out[probe]["best64"]["finished"] >= .9 * len(maps):
            horizon = probe
    if horizon is None:
        raise RuntimeError("no candidate length lets the best hand rule finish 90% of validation maps")
    record = {"pool": "data/val64.npz", "candidates": list(CANDIDATES), "horizon": horizon, "results": out,
              "rule": "the shortest candidate length at which the best hand rule finishes at least 90% of the 48 "
                      "validation maps"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "horizon.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"long-mission horizon: {horizon} ticks")


def build():
    hz = json.loads((OUT / "horizon.json").read_text())
    H = int(hz["horizon"])
    big = ["--train-pool", "data/train64.npz", "--val-pool", "data/val64.npz"]
    long = ["--steps", str(LONG), "--eval-every", str(EVAL)]
    mlp = {"trainer": "proposal_train", "module": "lunar.proposal_train"}
    arms = {
        "L-full": {**mlp, "args": ["--variant", "full", *big, *long], "settings": ["std64"],
                   "description": "per-rover credit + shaping, three times the training, 512-tick missions"},
        "L-shared": {**mlp, "args": ["--variant", "shared", *big, *long], "settings": ["std64"],
                     "description": "shared team score, three times the training, 512-tick missions"},
        "H-full": {**mlp, "args": ["--variant", "full", "--horizon", str(H), *big, *long], "settings": ["std64long"],
                   "description": f"per-rover credit + shaping, {H}-tick missions, three times the training"},
        "H-shared": {**mlp, "args": ["--variant", "shared", "--horizon", str(H), *big, *long], "settings": ["std64long"],
                     "description": f"shared team score, {H}-tick missions, three times the training"},
    }
    for a in arms.values():
        a["seeds"] = 5
    q = json.loads(Path("results/proposal/relay_q.json").read_text())["relay64"]["selected_q"]
    hands = {"relay64": {"kind": "relay", "q": q, "settings": ["std64long"],
                         "description": "the proposal's handwritten relay strategy (Q tuned at 512 ticks)"},
             "best64": {"kind": "coord", "spec": BEST_SPEC, "settings": ["std64long"],
                        "description": "strongest hand rule from the learning-advantage study"}}
    settings = {"std64": {"suite": "std64", "team": 3, "horizon": 512}, "std64long": {"suite": "std64", "team": 3, "horizon": H}}

    def c(cid, setting, first, second, metric="coverage_auc", predict=None, note=""):
        return {"id": cid, "setting": setting, "first": first, "second": second, "metric": metric,
                "predicted_sign": predict, "note": note}
    contrasts = [c(f"LT-{m}", "std64", "L-full", "L-shared", m, s, "three times the training: method vs shared score")
                 for m, s in FIVE]
    contrasts += [c("LT-gain-full", "std64", "L-full", "main:F-full", note="three times vs one times the training"),
                  c("LT-gain-shared", "std64", "L-shared", "main:F-shared", note="three times vs one times the training")]
    long_metrics = (("complete", 1), ("steps", -1), ("coverage_auc", 1), ("coverage", 1), ("poi_time", -1),
                    ("overlap", -1), ("useful_send_fraction", 1))
    contrasts += [c(f"LM-{m}", "std64long", "H-full", "H-shared", m, s, "long missions: method vs shared score")
                  for m, s in long_metrics]
    for m, s in (("complete", 1), ("steps", -1), ("coverage_auc", 1)):
        contrasts += [c(f"LR-{m}", "std64long", "H-full", "hand:relay64", m, s, "long missions: method vs relay strategy"),
                      c(f"LB-{m}", "std64long", "H-full", "hand:best64", m, None, "long missions: method vs best hand rule"),
                      c(f"LS-{m}", "std64long", "H-shared", "hand:best64", m, None, "long missions: shared vs best hand rule")]
    used = sorted({("F-full", "std64"), ("F-shared", "std64")})
    seeds = main_seeds()
    files = [MAIN / "episodes" / s / f"{a}-{seed}.{ext}" for a, s in used for seed in seeds[a] for ext in ("csv", "json")]
    files += [MAIN / "maps" / "std64.npz", MAIN / "derived.json", MAIN / "protocol.json", Path("data/train64.npz"),
              Path("data/val64.npz"), Path(BEST_SPEC), Path("results/proposal/relay_q.json"), OUT / "horizon.json"]
    now = time.time()
    round_ = math.floor((now + 600 - ps.DRAND_GENESIS) / ps.DRAND_PERIOD) + 1
    protocol = {"study": "proposal-study second addendum", "arms": arms, "hands": hands, "settings": settings,
                "contrasts": contrasts, "horizon": 512, "long_horizon": H, "bootstrap": 10000,
                "beacon": {"service": "drand mainnet", "chain": ps.DRAND_CHAIN, "round": round_,
                           "round_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           time.gmtime(ps.DRAND_GENESIS + (round_ - 1) * ps.DRAND_PERIOD))},
                "code_sha256": {f: ps.sha_norm(f) for f in CODE},
                "input_sha256": {Path(f).as_posix(): ps.sha_norm(f) for f in files}}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"protocol written: {len(arms)} arms, {len(contrasts)} contrasts, long missions {H} ticks, "
          f"beacon round {round_} at {protocol['beacon']['round_time_utc']}")


def verify():
    ps.verify()


def prepare(commit):
    verify()
    if (OUT / "derived.json").exists():
        raise FileExistsError("prepare runs exactly once")
    p = ps.plan()
    full = ps.git("rev-parse", commit)
    first = ps.git("log", "--diff-filter=A", "--format=%H", "--", f":(top){PROTOCOL_PATH}").splitlines()
    if not first or first[-1] != full:
        raise ValueError(f"{full} is not the commit that first added the protocol ({first[-1:] or 'none'})")
    if json.loads(ps.git("show", f"{full}:{PROTOCOL_PATH}")) != p:
        raise ValueError("protocol.json differs from the freezing commit")
    with urllib.request.urlopen(f"https://api.drand.sh/{p['beacon']['chain']}/public/{p['beacon']['round']}", timeout=30) as r:
        data = json.loads(r.read().decode())
    if int(data["round"]) != int(p["beacon"]["round"]):
        raise ValueError("beacon round mismatch")
    randomness = data["randomness"]
    base = hashlib.sha256(f"proposal-addendum2:{full}:{randomness}".encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
    seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
             for arm, a in p["arms"].items()}
    boot = int(rng.integers(10 ** 6, 10 ** 9))
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MAIN / "maps" / "std64.npz", OUT / "maps" / "std64.npz")
    if ps.sha_norm(OUT / "maps" / "std64.npz") != p["input_sha256"][(MAIN / "maps" / "std64.npz").as_posix()]:
        raise ValueError("copied map file does not match the frozen hash")
    main = json.loads((MAIN / "derived.json").read_text())
    out = {"commit": full, "commit_time": ps.git("show", "-s", "--format=%cI", full),
           "beacon": {**p["beacon"], "randomness": randomness}, "seeds": seeds, "bootstrap_seed": boot,
           "draw_seed": main["draw_seed"], "maps_from": MAIN.as_posix() + "/maps"}
    (OUT / "derived.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("commit", "seeds", "bootstrap_seed", "draw_seed")}, indent=2))


# ---------------------------------------------------------------------------------------------- training
def is_done(arm, seed):
    return (ps.run_dir(arm, seed) / "complete.json").exists()


def command(arm, seed):
    a = ps.plan()["arms"][arm]
    return [str(Path(ps.CPU_PY).resolve()), "-m", a["module"], "--output", str(ps.run_dir(arm, seed)), "--seed", str(seed),
            *a["args"]]


def train_all(workers):
    verify()
    p, d = ps.plan(), ps.derived()
    todo = [(a, s) for a in p["arms"] for s in d["seeds"][a] if not is_done(a, s)]
    for a, s in todo:
        if ps.run_dir(a, s).exists():
            raise FileExistsError(f"Partial run at {ps.run_dir(a, s)}")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    running = []
    for arm, seed in todo:
        while sum(q.poll() is None for q in running) >= workers:
            time.sleep(10)
        running.append(subprocess.Popen(command(arm, seed), stdout=open(OUT / "logs" / f"train-{arm}-{seed}.log", "w"),
                                        stderr=subprocess.STDOUT))
    codes = [q.wait() for q in running]
    failed = [t for t in todo if not is_done(*t)]
    if failed or any(codes):
        raise RuntimeError(f"Training failed for {failed} (exit codes {codes})")


# ---------------------------------------------------------------------------------------------- evaluation
def horizon_of(setting):
    return int(ps.plan()["settings"][setting]["horizon"])


def evaluate_job(job):
    import torch
    torch.set_num_threads(1)
    setting, kind, arm, seed, hand = job
    name = f"hand-{hand}" if kind == "hand" else f"{arm}-{seed}"
    out = ps.episode_path(setting, name)
    s, maps, _ = ps.setting_maps(setting)
    H = horizon_of(setting)
    stamp = {"draw_seed": ps.derived()["draw_seed"], "maps_sha256": ps.sha_norm(OUT / "maps" / f"{s['suite']}.npz"),
             "setting": s, "horizon": H, "env": ps.env_args(setting, arm if kind != "hand" else None)}
    if kind == "hand":
        stamp["hand"] = ps.plan()["hands"][hand]
        rows = hand_rows(maps, stamp["hand"], H, ps.env_args(setting))
    else:
        from .advised import load
        from .proposal_train import evaluate
        ckpt = ps.run_dir(arm, seed) / "best.pt"
        stamp["checkpoint_sha256"] = ps.sha_norm(ckpt)
        rows = evaluate(maps, load(ckpt)[0], horizon=H, seed=ps.derived()["draw_seed"], kwargs=ps.env_args(setting, arm))
        rows = [{"map": i, **{k: float(r[k]) for k in ps.METRICS}} for i, r in enumerate(rows)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(stamp, indent=2) + "\n")
    return str(out)


def jobs():
    p, d = ps.plan(), ps.derived()
    work = [(s, "learned", arm, seed, None) for arm, a in p["arms"].items() for s in a["settings"] for seed in d["seeds"][arm]]
    work += [(s, "hand", None, None, h) for h, x in p["hands"].items() for s in x["settings"]]
    return work


def evaluate_all(workers):
    verify()
    p, d = ps.plan(), ps.derived()
    missing = [(a, s) for a in p["arms"] for s in d["seeds"][a] if not is_done(a, s)]
    if missing:
        raise FileNotFoundError(f"unfinished training runs: {missing[:3]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(evaluate_job, jobs(), chunksize=1):
            print(path, flush=True)


# ---------------------------------------------------------------------------------------------- analysis
def read(path, metric):
    stamp = json.loads(path.with_suffix(".json").read_text())
    if stamp["draw_seed"] != ps.derived()["draw_seed"]:
        raise ValueError(f"{path} used another draw")
    with path.open(newline="") as f:
        return np.array([float(r[metric]) for r in csv.DictReader(f)])


def table(setting, ref, metric):
    """ref: '<arm>', 'main:<main-study arm>' or 'hand:<hand>'; seeds x maps."""
    if ref.startswith("main:"):
        return np.stack([read(MAIN / "episodes" / setting / f"{ref[5:]}-{s}.csv", metric) for s in main_seeds()[ref[5:]]])
    if ref.startswith("hand:"):
        return read(ps.episode_path(setting, f"hand-{ref[5:]}"), metric)[None, :]
    return np.stack([read(ps.episode_path(setting, f"{ref}-{s}"), metric) for s in ps.derived()["seeds"][ref]])


def analyze():
    verify()
    p, d = ps.plan(), ps.derived()
    rng = np.random.default_rng(d["bootstrap_seed"])
    rows = []
    for ct in p["contrasts"]:
        a, b = table(ct["setting"], ct["first"], ct["metric"]), table(ct["setting"], ct["second"], ct["metric"])
        n = min(a.shape[1], b.shape[1])
        a, b = a[:, :n], b[:, :n]
        scale = 1 if ct["metric"] in TICKS else 100
        r = ps.summarize(a.mean() - b.mean(), ps.bootstrap(lambda x, y: x - y, [a, b], rng, p["bootstrap"]),
                         ct["predicted_sign"], scale)
        r.update({"first_mean": scale * a.mean(), "second_mean": scale * b.mean(), "seeds": len(a), "maps": n,
                  "seeds_higher": int((a.mean(1) > b.mean()).sum()) if len(a) > 1 else None})
        rows.append({**ct, **r})
    curves = {}
    for arm in p["arms"]:
        v = []
        for s in d["seeds"][arm]:
            with (ps.run_dir(arm, s) / "validation.csv").open(newline="") as f:
                v.append([float(x["coverage_auc"]) for x in csv.DictReader(f)])
        L = min(len(x) for x in v)
        arr = 100 * np.array([x[:L] for x in v])
        curves[arm] = {"mean": arr.mean(0).round(2).tolist(), "sd": arr.std(0).round(2).tolist()}
    means = {}
    for setting in p["settings"]:
        names = [a for a, x in p["arms"].items() if setting in x["settings"]]
        names += [f"hand:{h}" for h, x in p["hands"].items() if setting in x["settings"]]
        names += sorted({r[k] for r in rows if r["setting"] == setting for k in ("first", "second") if r[k].startswith("main:")})
        means[setting] = {}
        for n in names:
            m = {k: float(table(setting, n, k).mean()) for k in MEAN_METRICS}
            if not n.startswith("hand:"):
                m["seed_sd_area"] = float(100 * table(setting, n, "coverage_auc").mean(1).std())
            means[setting][n] = m
    result = {"protocol_sha256": ps.sha_norm(OUT / "protocol.json"), "derived_sha256": ps.sha_norm(OUT / "derived.json"),
              "long_horizon": p["long_horizon"], "contrasts": rows, "validation_curves": curves, "means": means}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in rows:
        flag = "" if r["predicted_sign"] is None else (
            "HELD" if r["prediction_held"] else ("CONTRADICTED" if r["prediction_contradicted"] else "not shown"))
        print(f"{r['id']:26} {r['first']:13} - {r['second']:14} {r['metric']:21} {r['difference']:+9.2f} "
              f"[{r['low95']:+.2f}, {r['high95']:+.2f}] {flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure-horizon")
    sub.add_parser("build")
    pr = sub.add_parser("prepare")
    pr.add_argument("--commit", required=True)
    tr = sub.add_parser("train-all")
    tr.add_argument("--workers", type=int, default=20)
    ev = sub.add_parser("evaluate-all")
    ev.add_argument("--workers", type=int, default=16)
    sub.add_parser("analyze")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "measure-horizon":
        measure_horizon()
    elif a.cmd == "build":
        build()
    elif a.cmd == "prepare":
        prepare(a.commit)
    elif a.cmd == "train-all":
        train_all(a.workers)
    elif a.cmd == "evaluate-all":
        evaluate_all(a.workers)
    elif a.cmd == "analyze":
        analyze()
    else:
        verify()
        print("frozen inputs verified")


if __name__ == "__main__":
    main()
