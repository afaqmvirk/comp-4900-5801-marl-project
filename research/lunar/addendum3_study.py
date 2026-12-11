"""Frozen third addendum: does the shared reward's lead depend on the centralized critic? (PROPOSAL_ADDENDUM3_PROTOCOL.md)

The main study's shared team reward beat per-rover credit, and the explanation offered afterwards is that a critic
which sees the whole state (46 privileged inputs) makes the shared reward a clear enough signal. The main study
removed those inputs only from per-rover credit (S-ippo, 32x32). This addendum removes them from both rewards:
F-ippo and F-shared-ippo at 64x64, S-shared-ippo at 32x32, scored on the main study's test maps with its action
draw and compared with its F-full, F-shared, S-full, S-shared and S-ippo. F-ippo is the main study's ippo variant;
the shared reward without the inputs uses lunar.addendum3_train, which only rebinds the critic's input. Same
safeguards and machinery as lunar.addendum2_study, with its own folder (results/proposal/addendum3), and learner
seeds and a bootstrap seed derived from this protocol's first commit and a later drand round.
"""
from __future__ import annotations

import os

os.environ["PROPOSAL_OUT"] = os.environ.get("ADDENDUM3_OUT", "results/proposal/addendum3")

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
assert OUT == Path(os.environ["PROPOSAL_OUT"]), "lunar.proposal_study was imported before lunar.addendum3_study"
MAIN = Path("results/proposal/study")
PROTOCOL_PATH = "research/results/proposal/addendum3/protocol.json"
CODE = ps.CODE + ["lunar/addendum3_study.py", "lunar/addendum3_train.py"]
SUITES = ("std64", "std32")
FIVE = (("coverage_auc", 1), ("coverage", 1), ("poi_time", -1), ("overlap", -1), ("useful_send_fraction", 1))
TICKS = ("steps", "poi_time", "relay_cells", "sends")
MEAN_METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction")


def main_seeds():
    return json.loads((MAIN / "derived.json").read_text())["seeds"]


# ---------------------------------------------------------------------------------------------- protocol
def build():
    big = ["--train-pool", "data/train64.npz", "--val-pool", "data/val64.npz"]
    small = ["--train-pool", f"{ps.POOL32}/train32.npz", "--val-pool", f"{ps.POOL32}/val32.npz"]
    common = ["--steps", str(ps.STEPS), "--eval-every", "524288"]
    arms = {
        "F-ippo": {"trainer": "proposal_train", "module": "lunar.proposal_train", "args": ["--variant", "ippo", *big, *common],
                   "settings": ["std64"],
                   "description": "64x64: per-rover credit + shaping without the critic's privileged inputs (the main "
                                  "study's ippo variant, as in S-ippo)"},
        "F-shared-ippo": {"trainer": "proposal_train", "module": "lunar.addendum3_train",
                          "args": ["--variant", "shared", "--critic", "local", *big, *common], "settings": ["std64"],
                          "description": "64x64: the shared team reward without the critic's privileged inputs"},
        "S-shared-ippo": {"trainer": "proposal_train", "module": "lunar.addendum3_train",
                          "args": ["--variant", "shared", "--critic", "local", *small, *common], "settings": ["std32"],
                          "description": "32x32: the shared team reward without the critic's privileged inputs"},
    }
    for a in arms.values():
        a["seeds"] = 5
    settings = {s: {"suite": s, "team": 3} for s in SUITES}

    def c(cid, setting, first, second, metric="coverage_auc", predict=None, note=""):
        return {"id": cid, "setting": setting, "first": first, "second": second, "metric": metric,
                "predicted_sign": predict, "note": note}
    contrasts = [c(f"X2-{m}", "std64", "F-ippo", "F-shared-ippo", m, s, "without the privileged inputs: method vs shared")
                 for m, s in FIVE]
    contrasts += [c("X3-shared", "std64", "main:F-shared", "F-shared-ippo", predict=1,
                    note="shared reward: with vs without the privileged inputs"),
                  c("X3-full", "std64", "main:F-full", "F-ippo", note="method: with vs without the privileged inputs")]
    contrasts += [c(f"X4-{m}", "std32", "main:S-ippo", "S-shared-ippo", m, s, "32x32 without the privileged inputs: method vs shared")
                  for m, s in (("complete", 1), ("steps", -1), ("coverage_auc", 1))]
    big4 = [[1, "F-ippo", "std64"], [-1, "F-shared-ippo", "std64"], [-1, "main:F-full", "std64"], [1, "main:F-shared", "std64"]]
    small4 = [[1, "main:S-ippo", "std32"], [-1, "S-shared-ippo", "std32"], [-1, "main:S-full", "std32"],
              [1, "main:S-shared", "std32"]]
    combos = [{"id": "X1", "metric": "coverage_auc", "predicted_sign": 1, "terms": big4,
               "note": "method minus shared without the privileged inputs, minus the same with them (M1), same 256 maps"},
              {"id": "X4i-complete", "metric": "complete", "predicted_sign": 1, "terms": small4,
               "note": "32x32: method minus shared without the inputs, minus the same with them (S1)"},
              {"id": "X4i-steps", "metric": "steps", "predicted_sign": -1, "terms": small4,
               "note": "32x32: method minus shared without the inputs, minus the same with them (S1)"}]
    used = sorted({("F-full", "std64"), ("F-shared", "std64"), ("S-full", "std32"), ("S-shared", "std32"), ("S-ippo", "std32")})
    seeds = main_seeds()
    files = [MAIN / "episodes" / s / f"{a}-{seed}.{ext}" for a, s in used for seed in seeds[a] for ext in ("csv", "json")]
    files += [MAIN / "runs" / a / str(seed) / "validation.csv" for a in ("F-full", "F-shared", "S-ippo") for seed in seeds[a]]
    files += [MAIN / "maps" / f"{s}.npz" for s in SUITES]
    files += [MAIN / "derived.json", MAIN / "protocol.json", Path("data/train64.npz"), Path("data/val64.npz"),
              Path(f"{ps.POOL32}/train32.npz"), Path(f"{ps.POOL32}/val32.npz")]
    now = time.time()
    round_ = math.floor((now + 600 - ps.DRAND_GENESIS) / ps.DRAND_PERIOD) + 1
    protocol = {"study": "proposal-study third addendum", "arms": arms, "hands": {}, "settings": settings,
                "contrasts": contrasts, "combos": combos, "horizon": 512, "bootstrap": 10000,
                "beacon": {"service": "drand mainnet", "chain": ps.DRAND_CHAIN, "round": round_,
                           "round_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           time.gmtime(ps.DRAND_GENESIS + (round_ - 1) * ps.DRAND_PERIOD))},
                "code_sha256": {f: ps.sha_norm(f) for f in CODE},
                "input_sha256": {Path(f).as_posix(): ps.sha_norm(f) for f in files}}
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
    with urllib.request.urlopen(f"https://api.drand.sh/{p['beacon']['chain']}/public/{p['beacon']['round']}", timeout=30) as r:
        data = json.loads(r.read().decode())
    if int(data["round"]) != int(p["beacon"]["round"]):
        raise ValueError("beacon round mismatch")
    randomness = data["randomness"]
    base = hashlib.sha256(f"proposal-addendum3:{full}:{randomness}".encode()).digest()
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
def jobs():
    p, d = ps.plan(), ps.derived()
    return [(s, "learned", arm, seed, None, "cpu") for arm, a in p["arms"].items() for s in a["settings"]
            for seed in d["seeds"][arm]]


def evaluate_all(workers):
    verify()
    p, d = ps.plan(), ps.derived()
    missing = [(a, s) for a in p["arms"] for s in d["seeds"][a] if not is_done(a, s)]
    if missing:
        raise FileNotFoundError(f"unfinished training runs: {missing[:3]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(ps.evaluate_job, jobs(), chunksize=1):
            print(path, flush=True)


# ---------------------------------------------------------------------------------------------- analysis
def read(path, metric):
    stamp = json.loads(path.with_suffix(".json").read_text())
    if stamp["draw_seed"] != ps.derived()["draw_seed"]:
        raise ValueError(f"{path} used another draw")
    with path.open(newline="") as f:
        return np.array([float(r[metric]) for r in csv.DictReader(f)])


def table(setting, ref, metric):
    """ref: '<arm>' or 'main:<main-study arm>'; seeds x maps."""
    if ref.startswith("main:"):
        return np.stack([read(MAIN / "episodes" / setting / f"{ref[5:]}-{s}.csv", metric) for s in main_seeds()[ref[5:]]])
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
    rows = []
    for ct in p["contrasts"]:
        a, b = table(ct["setting"], ct["first"], ct["metric"]), table(ct["setting"], ct["second"], ct["metric"])
        n = min(a.shape[1], b.shape[1])
        a, b = a[:, :n], b[:, :n]
        scale = 1 if ct["metric"] in TICKS else 100
        r = ps.summarize(a.mean() - b.mean(), ps.bootstrap(lambda x, y: x - y, [a, b], rng, p["bootstrap"]),
                         ct["predicted_sign"], scale)
        r.update({"first_mean": scale * a.mean(), "second_mean": scale * b.mean(), "seeds": len(a), "maps": n,
                  "seeds_higher": int((a.mean(1) > b.mean()).sum())})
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
    for ref in [*p["arms"], "main:F-full", "main:F-shared", "main:S-ippo"]:
        v = validation_rows(ref)
        L = min(len(x) for x in v)
        arr = 100 * np.array([x[:L] for x in v])
        curves[ref] = {"mean": arr.mean(0).round(2).tolist(), "sd": arr.std(0).round(2).tolist()}
    means = {}
    for setting in p["settings"]:
        names = [a for a, x in p["arms"].items() if setting in x["settings"]]
        names += sorted({r[k] for r in rows if r.get("setting") == setting for k in ("first", "second") if r[k].startswith("main:")}
                        | {ref for cb in p["combos"] for _, ref, s in cb["terms"] if s == setting and ref.startswith("main:")})
        means[setting] = {}
        for n in names:
            m = {k: float(table(setting, n, k).mean()) for k in MEAN_METRICS}
            m["seed_sd_area"] = float(100 * table(setting, n, "coverage_auc").mean(1).std())
            means[setting][n] = m
    result = {"protocol_sha256": ps.sha_norm(OUT / "protocol.json"), "derived_sha256": ps.sha_norm(OUT / "derived.json"),
              "contrasts": rows, "validation_curves": curves, "means": means}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in rows:
        flag = "" if r["predicted_sign"] is None else (
            "HELD" if r["prediction_held"] else ("CONTRADICTED" if r["prediction_contradicted"] else "not shown"))
        label = "interaction" if "terms" in r else f"{r['first']} - {r['second']}"
        print(f"{r['id']:16} {label:32} {r['metric']:21} {r['difference']:+9.2f} [{r['low95']:+.2f}, {r['high95']:+.2f}] {flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    pr = sub.add_parser("prepare")
    pr.add_argument("--commit", required=True)
    tr = sub.add_parser("train-all")
    tr.add_argument("--workers", type=int, default=15)
    ev = sub.add_parser("evaluate-all")
    ev.add_argument("--workers", type=int, default=15)
    sub.add_parser("analyze")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "build":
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
