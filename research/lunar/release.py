"""Verify the published model inputs, selected checkpoints, endpoints and raw trace hashes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .evaluate import write_csv
from .maps import digest, load_pool
from .study import SEEDS, SCALES, ROOT, data


TRAINING_SOURCES = ("lunar/learn.py","lunar/recurrent.py","lunar/maps.py","lunar/env.py",
                    "native/bridge.cpp","native/sim.cpp","native/sim.hpp",
                    "native/features.cpp","native/features.hpp")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run():
    manifest = json.loads(Path("data/manifest.json").read_text())
    unique = set()
    for suite, meta in manifest.items():
        pool = load_pool(data(suite))
        check(list(pool.shape) == meta["shape"] and digest(pool) == meta["sha256_raw"],
              f"Modified terrain pool {suite}")
        ids = {digest(m) for m in pool}
        check(len(ids) == len(pool) and not (ids & unique), f"Split leakage in {suite}")
        unique.update(ids)
    source_hash = {k:sha(Path(k)) for k in TRAINING_SOURCES}
    pools = {}
    rows = []
    for scale,(tr,va,_,horizon,steps,methods) in SCALES.items():
        for suite in (tr, va):
            pools[suite] = sha(data(suite))
        for method in methods:
            for seed in SEEDS:
                path = ROOT / "runs" / scale / method / str(seed)
                state = torch.load(path/"best.pt",map_location="cpu",weights_only=True)
                meta = json.loads((path/"run.json").read_text())
                cfg = meta["config"]
                check(cfg["seed"]==seed and cfg["steps"]==steps and cfg["horizon"]==horizon,
                      f"Unexpected experiment setting {path}")
                variant = "full" if method in ("auto","lander") else method
                check(cfg["variant"]==variant and cfg["auto_send"]==(method=="auto")
                      and cfg["peer_off"]==(method=="lander"), f"Variant mismatch {path}")
                check((cfg["batch"],cfg["rollout"],cfg["team_size"],cfg["weight"])==(64,32,3,.75),
                      f"Batch/representation or credit blend differs at {path}")
                saved_hash = {k.replace("\\","/"):v for k,v in meta["source_sha256"].items()}
                for src, expected in source_hash.items():
                    check(saved_hash.get(src)==expected, f"Simulator/learner changed for {path}: {src}")
                check(meta["map_sha256"]=={"train":pools[tr],"validation":pools[va]},
                      f"Training maps changed for {path}")
                with (path/"validation.csv").open(newline="") as f:
                    curve = list(csv.DictReader(f))
                eligible = curve[1:]
                check([int(row["steps"]) for row in curve] == list(range(0,steps+1,131072)),
                      f"Unexpected validation checkpoints {path}")
                best = max(eligible,key=lambda row:float(row["coverage_auc"]))
                check(state["steps"]==int(best["steps"]) and abs(float(best["coverage_auc"])
                      -state["validation_auc"])<1.e-12, f"Released actor differs from selection {path}")
                check(state["seed"]==seed and state["variant"]==variant, f"Checkpoint metadata {path}")
                final = torch.load(path/"last.pt",map_location="cpu",weights_only=True)
                check(final["steps"]==steps and final["seed"]==seed and final["variant"]==variant
                      and all(k in final for k in ("critic","optimizer","rng","collector")),
                      f"Incomplete resumable checkpoint {path}")
                rows.append({"scale":scale,"method":method,"seed":seed,"budget":steps,
                             "checkpoint_step":state["steps"],"validation_area":state["validation_auc"],
                             "actor_sha256":sha(path/"best.pt"),"resume_sha256":sha(path/"last.pt")})
    with (ROOT/"traces/verification.csv").open(newline="") as f:
        traces = list(csv.DictReader(f))
    for entry in traces:
        trace = ROOT/"traces"/entry["file"]
        check(sha(trace)==entry["trace_sha256"], f"Changed trace {trace}")
        checkpoint = ROOT/"runs"/entry["scale"]/"full"/"11"/"best.pt"
        check(sha(checkpoint)==entry["checkpoint_sha256"], f"Changed trace checkpoint {checkpoint}")
    repeat = json.loads((ROOT/"reproduction.json").read_text())
    original = ROOT/"runs"/repeat["scale"]/repeat["method"]/str(repeat["seed"])
    for f in ("best.pt","training.csv","validation.csv"):
        pair = repeat["comparisons"][f]
        check(sha(original/f)==pair["original_sha256"]==pair["independent_run_sha256"],
              f"Independent training reproduction hash differs for {f}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="write the verified checkpoint inventory")
    args = p.parse_args()
    rows = run()
    out = ROOT/"checkpoints.csv"
    if args.write:
        write_csv(out,rows)
    else:
        with out.open(newline="") as f:
            archived = list(csv.DictReader(f))
        check(archived==[{k:str(v) for k,v in row.items()} for row in rows],
              "Released checkpoint inventory disagrees with files")
    print(f"Verified all terrain splits, core simulator and learner sources, "
          f"{len(rows)} selected and resumable checkpoints, and four replay records.")


if __name__=="__main__":
    main()
