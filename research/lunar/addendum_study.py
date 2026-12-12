"""Frozen addendum to the proposal-completion study: the three steps of the proposal it left open.

See PROPOSAL_ADDENDUM_PROTOCOL.md. It reuses lunar.proposal_study's machinery with its own folder
(results/proposal/addendum). New arms are scored on the main study's test maps with the main study's action draw,
so they pair map for map and draw for draw with the main study's arms. Learner seeds and the bootstrap seed come
from SHA-256 of the commit that first added this protocol and the randomness of a drand round published after it.

1. Tune w over {0.5, 0.75, 1} on validation maps: F-w50 and F-w100 (w = 0.75 is the main study's F-full).
2. The research question with the proposal's CNN actor: F-cnn-shared and F-cnn-flat against the main study's F-cnn.
3. The proposal's contingency: F5-full against F5-shared, both trained and tested with 5 rovers.
"""
from __future__ import annotations

import os

os.environ["PROPOSAL_OUT"] = os.environ.get("ADDENDUM_OUT", "results/proposal/addendum")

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
assert OUT == Path(os.environ["PROPOSAL_OUT"]), "lunar.proposal_study was imported before lunar.addendum_study"
MAIN = Path("results/proposal/study")
PROTOCOL_PATH = "research/results/proposal/addendum/protocol.json"
CODE = ps.CODE + ["lunar/addendum_study.py", "lunar/addendum_train.py"]
SUITES = ["std64", "dense64", "sparse64", "grid48", "grid80"]
G = ["dense64", "sparse64", "grid48", "grid80", "team2", "team4", "team5"]
FIVE = (("coverage_auc", 1), ("coverage", 1), ("poi_time", -1), ("overlap", -1), ("useful_send_fraction", 1))
TICKS = ("steps", "poi_time", "relay_cells", "sends")
MEAN_METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction")


def main_seeds():
    return json.loads((MAIN / "derived.json").read_text())["seeds"]


# ---------------------------------------------------------------------------------------------- protocol
def build():
    big = ["--train-pool", "data/train64.npz", "--val-pool", "data/val64.npz"]
    common = ["--steps", str(ps.STEPS), "--eval-every", "524288"]
    cnn = ["--no-coord-vote", "--device", "cuda", *common]
    mlp = {"trainer": "proposal_train", "module": "lunar.addendum_train"}
    gpu = {"trainer": "mapnet", "module": "lunar.mapnet"}
    arms = {
        "F-w50": {**mlp, "args": ["--variant", "full", "--weight", "0.5", *big, *common], "settings": ["std64"],
                  "description": "the proposal's method with w = 0.5"},
        "F-w100": {**mlp, "args": ["--variant", "full", "--weight", "1.0", *big, *common], "settings": ["std64"],
                   "description": "the proposal's method with w = 1 (deletion credit only)"},
        "F-cnn-shared": {**gpu, "args": ["--variant", "shared", *cnn], "settings": ["std64", *G],
                         "description": "the proposal's CNN actor on the shared team reward"},
        "F-cnn-flat": {**gpu, "args": ["--variant", "flat", *cnn], "settings": ["std64"],
                       "description": "the proposal's CNN actor on the flat reward"},
        "F5-full": {**mlp, "args": ["--variant", "full", "--team-size", "5", *big, *common], "settings": ["std64x5", "team5"],
                    "description": "the proposal's method, trained with 5 rovers"},
        "F5-shared": {**mlp, "args": ["--variant", "shared", "--team-size", "5", *big, *common],
                      "settings": ["std64x5", "team5"], "description": "the shared team reward, trained with 5 rovers"},
    }
    for a in arms.values():
        a["seeds"] = 5
    settings = {s: {"suite": s, "team": 3} for s in SUITES}
    settings.update({"team2": {"suite": "std64", "team": 2, "maps": 128}, "team4": {"suite": "std64", "team": 4, "maps": 128},
                     "team5": {"suite": "std64", "team": 5, "maps": 128}, "std64x5": {"suite": "std64", "team": 5}})

    def c(cid, setting, first, second, metric="coverage_auc", predict=None, note=""):
        return {"id": cid, "setting": setting, "first": first, "second": second, "metric": metric,
                "predicted_sign": predict, "note": note}
    contrasts = []
    for metric, sign in FIVE:
        contrasts += [c(f"T1-{metric}", "std64", "tuned", "main:F-shared", metric, sign, "method with tuned w vs shared reward"),
                      c(f"T2-{metric}", "std64", "tuned", "main:F-flat", metric, sign, "method with tuned w vs flat reward")]
    contrasts += [c("W50", "std64", "F-w50", "main:F-full", note="w = 0.5 vs w = 0.75"),
                  c("W100", "std64", "F-w100", "main:F-full", note="w = 1 vs w = 0.75")]
    for metric, sign in FIVE:
        contrasts += [c(f"C1-{metric}", "std64", "main:F-cnn", "F-cnn-shared", metric, sign, "CNN actor: method vs shared reward"),
                      c(f"C2-{metric}", "std64", "main:F-cnn", "F-cnn-flat", metric, sign, "CNN actor: method vs flat reward")]
    contrasts.append(c("C3", "std64", "F-cnn-shared", "main:F-shared", note="CNN vs MLP actor, both on the shared reward"))
    contrasts += [c(f"GC-{s}", s, "main:F-cnn", "F-cnn-shared", predict=1, note="CNN actor, generalization") for s in G]
    for metric, sign in FIVE:
        contrasts.append(c(f"P1-{metric}", "std64x5", "F5-full", "F5-shared", metric, sign, "trained and tested with 5 rovers"))
    contrasts += [c("P3", "team5", "F5-full", "main:F-full", note="trained with 5 vs 3 rovers, tested with 5"),
                  c("P4", "team5", "F5-shared", "main:F-shared", note="trained with 5 vs 3 rovers, tested with 5")]
    combos = [{"id": "P2", "metric": "coverage_auc", "predicted_sign": 1,
               "terms": [[1, "F5-full", "std64x5"], [-1, "F5-shared", "std64x5"], [-1, "main:F-full", "std64"],
                         [1, "main:F-shared", "std64"]],
               "note": "method minus shared reward, trained and tested with 5 rovers, minus the same with 3 (same 256 maps)"}]
    selection = {"candidates": {"0.5": "F-w50", "0.75": "main:F-full", "1.0": "F-w100"},
                 "rule": "highest mean over seeds of each run's best validation coverage_auc (maximum of validation.csv); "
                         "ties go to the smaller w"}
    used = sorted({("F-full", "std64"), ("F-full", "team5"), ("F-shared", "std64"), ("F-shared", "team5"),
                   ("F-flat", "std64"), ("F-cnn", "std64"), *(("F-cnn", s) for s in G)})
    seeds = main_seeds()
    files = [MAIN / "episodes" / s / f"{a}-{seed}.{ext}" for a, s in used for seed in seeds[a] for ext in ("csv", "json")]
    files += [MAIN / "runs" / "F-full" / str(seed) / "validation.csv" for seed in seeds["F-full"]]
    files += [MAIN / "maps" / f"{s}.npz" for s in SUITES]
    files += [MAIN / "derived.json", MAIN / "protocol.json", Path("data/train64.npz"), Path("data/val64.npz")]
    now = time.time()
    round_ = math.floor((now + 600 - ps.DRAND_GENESIS) / ps.DRAND_PERIOD) + 1
    protocol = {"study": "proposal-study addendum", "arms": arms, "hands": {}, "settings": settings,
                "contrasts": contrasts, "combos": combos, "selection": selection, "horizon": 512, "bootstrap": 10000,
                "beacon": {"service": "drand mainnet", "chain": ps.DRAND_CHAIN, "round": round_,
                           "round_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           time.gmtime(ps.DRAND_GENESIS + (round_ - 1) * ps.DRAND_PERIOD))},
                "code_sha256": {f: ps.sha_norm(f) for f in CODE},
                "input_sha256": {f.as_posix(): ps.sha_norm(f) for f in files}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"protocol written: {len(arms)} arms, {len(contrasts) + len(combos)} contrasts, beacon round {round_} at "
          f"{protocol['beacon']['round_time_utc']}")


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
    url = f"https://api.drand.sh/{p['beacon']['chain']}/public/{p['beacon']['round']}"
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read().decode())
    if int(data["round"]) != int(p["beacon"]["round"]):
        raise ValueError("beacon round mismatch")
    randomness = data["randomness"]
    base = hashlib.sha256(f"proposal-addendum:{full}:{randomness}".encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
    seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
             for arm, a in p["arms"].items()}
    boot = int(rng.integers(10 ** 6, 10 ** 9))
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    for s in SUITES:
        shutil.copyfile(MAIN / "maps" / f"{s}.npz", OUT / "maps" / f"{s}.npz")
        if ps.sha_norm(OUT / "maps" / f"{s}.npz") != p["input_sha256"][(MAIN / "maps" / f"{s}.npz").as_posix()]:
            raise ValueError(f"copied map file {s} does not match the frozen hash")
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
    py = str(Path(ps.GPU_PY if a["trainer"] == "mapnet" else ps.CPU_PY).resolve())
    return [py, "-m", a["module"], "--output", str(ps.run_dir(arm, seed)), "--seed", str(seed), *a["args"]]


def train_all(cpu_workers, gpu_workers):
    verify()
    p, d = ps.plan(), ps.derived()
    todo = [(a, s) for a in p["arms"] for s in d["seeds"][a] if not is_done(a, s)]
    for a, s in todo:
        if ps.run_dir(a, s).exists():
            raise FileExistsError(f"Partial run at {ps.run_dir(a, s)}")
    todo.sort(key=lambda t: p["arms"][t[0]]["trainer"] != "mapnet")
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
def jobs(gpu):
    p, d = ps.plan(), ps.derived()
    return [(s, "learned", arm, seed, None, "cuda" if gpu else "cpu") for arm, a in p["arms"].items()
            if (a["trainer"] == "mapnet") == gpu for s in a["settings"] for seed in d["seeds"][arm]]


def evaluate_job(job):
    return ps.evaluate_job(job)


def evaluate_all(workers, gpu=False):
    verify()
    p, d = ps.plan(), ps.derived()
    missing = [(a, s) for a in p["arms"] for s in d["seeds"][a]
               if (p["arms"][a]["trainer"] == "mapnet") == gpu and not is_done(a, s)]
    if missing:
        raise FileNotFoundError(f"unfinished training runs: {missing[:3]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(evaluate_job, jobs(gpu), chunksize=1):
            print(path, flush=True)


# ---------------------------------------------------------------------------------------------- analysis
def read(path, metric):
    stamp = json.loads(path.with_suffix(".json").read_text())
    if stamp["draw_seed"] != ps.derived()["draw_seed"]:
        raise ValueError(f"{path} used another draw")
    with path.open(newline="") as f:
        return np.array([float(r[metric]) for r in csv.DictReader(f)])


def table(setting, ref, metric):
    """ref: '<addendum arm>' or 'main:<main-study arm>'; seeds x maps."""
    if ref.startswith("main:"):
        arm = ref[5:]
        return np.stack([read(MAIN / "episodes" / setting / f"{arm}-{s}.csv", metric) for s in main_seeds()[arm]])
    return np.stack([read(ps.episode_path(setting, f"{ref}-{s}"), metric) for s in ps.derived()["seeds"][ref]])


def validation_rows(ref):
    arm, base, seeds = ((ref[5:], MAIN / "runs", main_seeds()[ref[5:]]) if ref.startswith("main:")
                        else (ref, OUT / "runs", ps.derived()["seeds"][ref]))
    out = []
    for s in seeds:
        with (base / arm / str(s) / "validation.csv").open(newline="") as f:
            out.append([float(r["coverage_auc"]) for r in csv.DictReader(f)])
    return out


def analyze():
    verify()
    p, d = ps.plan(), ps.derived()
    rng = np.random.default_rng(d["bootstrap_seed"])
    best = {w: float(np.mean([max(v) for v in validation_rows(ref)])) for w, ref in p["selection"]["candidates"].items()}
    chosen = max(sorted(best, key=float), key=lambda w: best[w])
    tuned = p["selection"]["candidates"][chosen]
    rows = []
    for ct in p["contrasts"]:
        first = tuned if ct["first"] == "tuned" else ct["first"]
        a, b = table(ct["setting"], first, ct["metric"]), table(ct["setting"], ct["second"], ct["metric"])
        n = min(a.shape[1], b.shape[1])
        a, b = a[:, :n], b[:, :n]
        scale = 1 if ct["metric"] in TICKS else 100
        r = ps.summarize(a.mean() - b.mean(), ps.bootstrap(lambda x, y: x - y, [a, b], rng, p["bootstrap"]),
                         ct["predicted_sign"], scale)
        r.update({"first_resolved": first, "first_mean": scale * a.mean(), "second_mean": scale * b.mean(),
                  "seeds_higher": int((a.mean(1) > b.mean()).sum()), "seeds": len(a), "maps": n})
        rows.append({**ct, **r})
    for cb in p["combos"]:
        arrays = [table(s, ref, cb["metric"]) for _, ref, s in cb["terms"]]
        weights = [w for w, _, _ in cb["terms"]]

        def fn(*ms, weights=weights):
            return sum(w * m for w, m in zip(weights, ms))
        scale = 1 if cb["metric"] in TICKS else 100
        r = ps.summarize(fn(*[x.mean() for x in arrays]), ps.bootstrap(fn, arrays, rng, p["bootstrap"]),
                         cb["predicted_sign"], scale)
        rows.append({**cb, **r, "parts": [scale * x.mean() for x in arrays]})
    curves = {}
    for arm in p["arms"]:
        v = validation_rows(arm)
        L = min(len(x) for x in v)
        arr = 100 * np.array([x[:L] for x in v])
        curves[arm] = {"mean": arr.mean(0).round(2).tolist(), "sd": arr.std(0).round(2).tolist()}
    means = {}
    for setting in p["settings"]:
        names = [a for a, x in p["arms"].items() if setting in x["settings"]]
        names += sorted({r[k] for r in rows if r.get("setting") == setting for k in ("first_resolved", "second")
                         if r.get(k, "").startswith("main:")})
        means[setting] = {}
        for n in names:
            m = {k: float(table(setting, n, k).mean()) for k in MEAN_METRICS}
            m["seed_sd_area"] = float(100 * table(setting, n, "coverage_auc").mean(1).std())
            means[setting][n] = m
    result = {"protocol_sha256": ps.sha_norm(OUT / "protocol.json"), "derived_sha256": ps.sha_norm(OUT / "derived.json"),
              "selection": {"mean_best_validation_area": best, "chosen_w": chosen, "tuned_arm": tuned},
              "contrasts": rows, "validation_curves": curves, "means": means}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"w chosen on validation: {chosen} ({tuned}); mean best validation area {best}")
    for r in rows:
        flag = "" if r["predicted_sign"] is None else (
            "HELD" if r["prediction_held"] else ("CONTRADICTED" if r["prediction_contradicted"] else "not shown"))
        label = f"{r.get('first_resolved', '')} - {r.get('second', '')}" if "terms" not in r else "combo"
        print(f"{r['id']:24} {label:36} {r['metric']:21} {r['difference']:+9.2f} [{r['low95']:+.2f}, {r['high95']:+.2f}] {flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    pr = sub.add_parser("prepare")
    pr.add_argument("--commit", required=True)
    tr = sub.add_parser("train-all")
    tr.add_argument("--cpu-workers", type=int, default=10)
    tr.add_argument("--gpu-workers", type=int, default=10)
    ev = sub.add_parser("evaluate-all")
    ev.add_argument("--workers", type=int, default=16)
    eg = sub.add_parser("evaluate-gpu")
    eg.add_argument("--workers", type=int, default=5)
    sub.add_parser("analyze")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "prepare":
        prepare(a.commit)
    elif a.cmd == "train-all":
        train_all(a.cpu_workers, a.gpu_workers)
    elif a.cmd == "evaluate-all":
        evaluate_all(a.workers)
    elif a.cmd == "evaluate-gpu":
        evaluate_all(a.workers, gpu=True)
    elif a.cmd == "analyze":
        analyze()
    else:
        verify()
        print("frozen inputs verified")


if __name__ == "__main__":
    main()
