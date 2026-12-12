"""Run the calibrated matrix, validate frontier thresholds, and evaluate every saved seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .evaluate import evaluate, write_csv


SEEDS = (11, 22, 33, 44, 55)
# Tuple fields: map file, horizon, training budget (joint env steps), learned conditions.
SCALES = {
    "base": ("train", "val", "test", 128, 1048576,
             ("full", "shared", "difference", "shaping", "flat", "ippo", "lander", "auto", "recurrent")),
    "large": ("train64", "val64", "size64", 512, 1048576,
              ("full", "shared", "flat", "lander")),
}
TRANSFER = {
    "small": ("small", 128, {}), "size24": ("size24", 128, {}),
    "size64": ("size64", 512, {}), "sparse": ("sparse", 128, {}),
    "dense": ("dense", 128, {}), "team2": ("test", 128, {"n":2}),
    "team4": ("test", 128, {"n":4}), "team5": ("test", 128, {"n":5}),
    "blackout": ("test", 128, {"blackout": True}), "no_peers": ("test", 128, {"peer":False}),
    "range6": ("test", 128, {"radio_range":6}),
}
ROOT = Path("results")


def data(name):
    return Path("data") / f"{name}.npz"


def jobs(scales, methods, seeds):
    return [(scale, method, seed) for seed in seeds for scale in scales
            for method in SCALES[scale][-1] if not methods or method in methods]


def train_job(scale, method, seed):
    train, val, _, horizon, steps, _ = SCALES[scale]
    out = ROOT / "runs" / scale / method / str(seed)
    args = [sys.executable, "-m", "lunar.learn", "--train-pool", str(data(train)),
            "--val-pool", str(data(val)), "--output", str(out),
            "--steps", str(steps), "--seed", str(seed), "--horizon", str(horizon),
            "--batch", "64", "--rollout", "32", "--minibatch", "1024",
            "--eval-every", "131072",
            "--variant", "full" if method in ("lander","auto") else method]
    if method == "lander":
        args.append("--peer-off")
    if method == "auto":
        args.append("--auto-send")
    if (out / "last.pt").exists():
        with (out / "validation.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        if records and int(records[-1]["steps"]) == steps and (out / "complete.json").exists():
            return
        args.append("--resume")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "console.txt").open("a", encoding="utf-8") as console:
        subprocess.run(args, stdout=console, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                OPENBLAS_NUM_THREADS="1"))
    (out / "complete.json").write_text(json.dumps({"joint_steps": steps, "seed": seed})+"\n")


def tune():
    rows = []
    for scale, (_, val, _, horizon, _, _) in SCALES.items():
        for q in (4,12,32):
            sample = evaluate(data(val), controller="frontier", horizon=horizon, q=q)
            summary = {k: sum(row[k] for row in sample)/len(sample) for k in sample[0]
                       if k not in ("map","map_hash")}
            rows.append({"scale":scale,"q":q, **summary})
            print(scale,q,summary,flush=True)
    write_csv(ROOT / "frontier_validation.csv", rows)


def selected_frontier_q(scale, path):
    with Path(path).open(newline="") as f:
        candidates = [r for r in csv.DictReader(f) if r["scale"] == scale]
    if not candidates:
        raise ValueError(f"No frontier validation results for {scale} in {path}")
    return int(max(candidates, key=lambda r: (float(r["coverage_auc"]), -int(r["q"])))["q"])


def baseline(scale):
    _, _, test, horizon, _, _ = SCALES[scale]
    q = selected_frontier_q(scale, ROOT / "frontier_validation.csv")
    for method in ("frontier","random"):
        rows = evaluate(data(test), controller=method, horizon=horizon, q=q, audit=True)
        write_csv(ROOT / "episodes" / scale / "nominal" / method / "0.csv", rows)


def eval_job(scale, method, seed):
    _, _, test, horizon, _, _ = SCALES[scale]
    run = ROOT / "runs" / scale / method / str(seed)
    if not (run / "complete.json").exists():
        raise RuntimeError(f"Incomplete training run: {run}")
    conditions = {"nominal": (test, horizon, {"peer":method!="lander", "auto_send":method=="auto"})}
    if scale == "base" and method in ("full","shared"):
        conditions.update(TRANSFER)
    for condition, (pool, limit, options) in conditions.items():
        path = ROOT / "episodes" / scale / condition / method / f"{seed}.csv"
        if path.exists():
            continue
        rows = evaluate(data(pool), run/"best.pt", n=options.get("n",3), horizon=limit,
                        **{k:v for k,v in options.items() if k != "n"})
        write_csv(path, rows)


def worker(job, action):
    if action == "train":
        train_job(*job)
    else:
        cmd = [sys.executable, "-m", "lunar.study", "eval-one",
               "--scales",job[0],"--methods",job[1],"--seeds",str(job[2])]
        subprocess.run(cmd, check=True, env=dict(os.environ, OMP_NUM_THREADS="1",
                                                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    print(action, *job, "complete", flush=True)


def traces():
    from .maps import digest, load_pool
    from .replay_check import verify

    accepted = []
    for scale in SCALES:
        method, seed = "full", 11
        _, _, test, limit, _, _ = SCALES[scale]
        path = ROOT / "episodes" / scale / "nominal" / method / f"{seed}.csv"
        with path.open(newline="") as f:
            ordered = sorted(csv.DictReader(f), key=lambda row:(float(row["coverage_auc"]),int(row["map"])))
        frozen_maps = load_pool(data(test))
        for tag,r in (("lowest",ordered[0]),("median",ordered[(len(ordered)-1)//2])):
            checkpoint = ROOT / "runs" / scale / method / str(seed) / "best.pt"
            trace = ROOT / "traces" / f"{scale}_{tag}.json"
            values = evaluate(data(test), checkpoint, horizon=limit, only=[int(r["map"])],
                              trace_path=trace, audit=True)[0]
            if any(abs(values[k]-float(r[k]))>1e-6 for k in values if k not in ("map","map_hash")):
                raise AssertionError(f"trace and saved episode disagree: {trace}")
            recorded = json.loads(trace.read_text(encoding="utf-8"))
            map_id = recorded["map"]
            raw_terrain = bytes(cell for row in recorded["terrain"] for cell in row)
            terrain_hash = hashlib.sha256(raw_terrain).hexdigest()
            if (map_id != int(r["map"]) or recorded["pool"] != data(test).name
                    or terrain_hash != digest(frozen_maps[map_id]) or terrain_hash != r["map_hash"]):
                raise AssertionError(f"trace terrain disagrees with archived evaluation map: {trace}")
            independent = verify(recorded)
            for name, value in independent.items():
                if abs(value - float(r[name])) > 1e-6:
                    raise AssertionError(f"independent replay disagrees with held-out {name}: {trace}")
            accepted.append({"scale": scale, "selection": tag, "file": trace.name, "map": map_id,
                             "map_sha256": terrain_hash, "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
                             "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                             "verified_frames": len(recorded["frames"]), **independent})
    write_csv(ROOT / "traces" / "verification.csv", accepted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train","eval","eval-one","tune","baseline","traces"])
    p.add_argument("--scales",nargs="+",choices=SCALES,default=list(SCALES))
    p.add_argument("--methods",nargs="+",default=[])
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.action == "tune":
        return tune()
    if a.action == "baseline":
        for scale in a.scales:
            baseline(scale)
        return
    if a.action == "traces":
        return traces()
    tasks = jobs(a.scales,a.methods,a.seeds)
    if not tasks:
        p.error("no matching jobs")
    if a.action == "eval-one":
        for job in tasks:
            eval_job(*job)
        return
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        futures = {executor.submit(worker,job,a.action):job for job in tasks}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                raise RuntimeError(f"failed job {futures[f]}") from e


if __name__ == "__main__":
    main()
