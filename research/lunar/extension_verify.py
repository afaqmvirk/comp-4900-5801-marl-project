"""Validate follow-up splits, every selected checkpoint, pairing and archived endpoint files."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .extension_maps import DATA
from .maps import digest, load_pool
from .replay_check import verify as replay_episode


OUT = Path("results/extension")
FILES = {
    "handoff": ("confirm/*/*/*.csv",40,1),
    "teams": ("*/*/*/*.csv",84,1),
    "replication": ("confirm/*/*.csv",20,1),
    "credit": ("episodes/*/*.csv",25,1),
    "transport": ("raw/*/*/*.csv",20,4),
    "hybrid": ("confirm/*/*/*.csv",18,1),
    "endurance": ("raw/*/*/episodes_*.csv",28,1),
    "dispatch": ("episodes/*/*.csv",27,1),
}


def rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def valid(test,message):
    if not test:
        raise ValueError(message)


def file_hash(path):
    payload = path.read_bytes()
    if path.suffix in {".csv",".json",".md",".txt",".py"}:
        payload = payload.replace(b"\r\n",b"\n")
    return hashlib.sha256(payload).hexdigest()


def map_ids():
    historical = json.loads(Path("data/manifest.json").read_text())
    occupied = {digest(m) for name in historical for m in load_pool(Path("data")/f"{name}.npz")}
    suites = {}
    for name,meta in json.loads((DATA/"manifest.json").read_text()).items():
        maps = load_pool(DATA/f"{name}.npz")
        ids = [digest(m) for m in maps]
        valid(digest(maps)==meta["sha256_terrain"] and len(ids)==len(set(ids))==meta["maps"],
              f"Corrupt follow-up map pool: {name}")
        valid(occupied.isdisjoint(ids),f"Overlap with another pool: {name}")
        occupied.update(ids)
        suites[name] = ids
    valid(len(suites)==4 and sum(map(len,suites.values()))==700,"Unexpected evaluation suites")
    return suites


def hybrid_seals():
    family = OUT / "hybrid"
    seeds = (11,22,33,44,55)
    entries = rows(family/"checkpoints.csv")
    selected = {(r["scale"],int(r["seed"])):r for r in entries}
    expected = {(scale,s) for scale in ("base","large") for s in seeds}
    valid(len(entries)==len(selected) and set(selected)==expected,"Hybrid checkpoint selection roster")
    endpoints = set()
    for scale in ("base","large"):
        endpoints.update(f"{scale}/learned/{seed}.csv" for seed in seeds)
        endpoints.update(f"{scale}/{control}/0.csv" for control in
                         ("uniform","prior","frontier_low","frontier_high"))
    actual = {p.relative_to(family/"confirm").as_posix()
              for p in (family/"confirm").glob("*/*/*.csv")}
    valid(actual==endpoints,"Hybrid confirmation roster")
    return selected


def check_hybrid(run, best, last, selection, source_hash, pool_hash):
    scale,seed = run.parent.name,int(run.name)
    marker = json.loads((run/"complete.json").read_text())
    meta = json.loads((run/"run.json").read_text())
    q,horizon = (12,128) if scale=="base" else (32,512)
    cfg = meta["config"]
    for state in (best,last):
        valid((state["scale"],state["q"],state["seed"])==(scale,q,seed),f"Hybrid actor identity {run}")
    valid((marker["seed"],marker["joint_steps"])==(seed,1048576) and
          (cfg["seed"],cfg["variant"],cfg["horizon"],cfg["steps"])==(seed,"shared",horizon,1048576),
          f"Hybrid training configuration {run}")
    valid(meta["planner_qs"]==[4,q,128] and meta["nominal_logit_prior"]==1.5,
          f"Hybrid guidance settings {run}")
    valid(meta["map_sha256"]==pool_hash[scale],f"Hybrid training terrain changed {run}")
    recorded = {k.replace("\\","/"):v for k,v in meta["source_sha256"].items()}
    valid(all(recorded.get(k)==v for k,v in source_hash.items()),f"Hybrid training source changed {run}")
    row = selection[(scale,seed)]
    valid(file_hash(run/"best.pt")==row["best_sha256"] and best["steps"]==int(row["steps"]) and
          abs(best["validation_auc"]-float(row["validation_auc"]))<1e-12,
          f"Hybrid selected actor disagrees with independent checkpoint seal {run}")


def inspect_runs():
    checkpoints = []
    hybrid = hybrid_seals()
    source_names = ("lunar/hybrid.py","lunar/learn.py","lunar/maps.py","lunar/env.py",
                    "native/bridge.cpp","native/sim.cpp","native/sim.hpp",
                    "native/features.cpp","native/features.hpp")
    sources = {n:file_hash(Path(n)) for n in source_names}
    pools = {scale:{role:file_hash(Path("data")/f"{name}{suffix}.npz")
                    for role,name in (("train","train"),("validation","val"))}
             for scale,suffix in (("base",""),("large","64"))}
    for family,expected in (("hybrid",10),("credit",15),("replication",20)):
        paths = sorted((OUT/family/"runs").rglob("best.pt"))
        valid(len(paths)==expected,f"Missing {family} training runs")
        for path in paths:
            run = path.parent
            curve = rows(run/"validation.csv")
            valid([int(r["steps"]) for r in curve]==list(range(0,1048577,131072)),f"Budget {run}")
            best_row = max(curve[1:],key=lambda row:float(row["coverage_auc"]))
            best = torch.load(path,map_location="cpu",weights_only=True)
            last = torch.load(run/"last.pt",map_location="cpu",weights_only=True)
            valid(best["steps"]==int(best_row["steps"]) and
                  abs(best["validation_auc"]-float(best_row["coverage_auc"]))<1e-12,
                  f"Validation selection differs for {run}")
            valid(last["steps"]==1048576 and int(rows(run/"training.csv")[-1]["steps"])==1048576,
                  f"Incomplete fit: {run}")
            if family=="hybrid":
                check_hybrid(run,best,last,hybrid,sources,pools)
            checkpoints.append({"run":run.relative_to(OUT).as_posix(),"seed":best["seed"],
                                "selected_step":best["steps"],"best_sha256":file_hash(path),
                                "last_sha256":file_hash(run/"last.pt")})
    return checkpoints


def verify_guided_trace():
    """Read and independently simulate the exact archived endurance success."""
    folder = OUT / "endurance"
    seed, horizon = 11, 8192
    archive = folder / "guided_median_success.json.gz"
    evidence = json.loads((folder/"guided_trace_verification.json").read_text(encoding="utf-8"))
    trace = json.loads(gzip.decompress(archive.read_bytes()))
    raw = rows(folder/"raw"/"guided"/str(seed)/f"episodes_{horizon}.csv")
    successes = sorted((r for r in raw if r["hit_100"]),key=lambda r:(int(r["hit_100"]),int(r["map"])))
    valid(bool(successes),"Guided endurance cohort contains no completed missions")
    episode = successes[(len(successes)-1)//2]
    map_id = int(episode["map"])
    pool = DATA / "endurance64.npz"
    checkpoint = OUT / "hybrid" / "runs" / "large" / str(seed) / "best.pt"
    grid = load_pool(pool)[map_id]
    valid(np.array_equal(grid,trace["terrain"]) and digest(grid)==evidence["map_sha256"]==episode["map_hash"],
          "Guided trace terrain differs from the selected endurance map")
    valid(file_hash(checkpoint)==evidence["checkpoint_sha256"]==episode["checkpoint_sha256"]
          and trace["checkpoint"]==checkpoint.as_posix(),"Guided trace checkpoint differs from the episode")
    valid(file_hash(archive)==evidence["artifact_sha256"] and evidence["artifact"]==archive.name,
          "Guided replay artifact hash differs")
    valid(trace["map"]==evidence["map"]==map_id and trace["horizon"]==int(episode["announced_horizon"])==horizon
          and trace["draw_seed"]==int(episode["draw_seed"])==102227 and trace["pool"]==pool.name
          and evidence["pool"]==pool.as_posix() and evidence["method"]==episode["method"]=="guided"
          and evidence["seed"]==int(episode["seed"])==seed,"Guided trace metadata differs from its raw row")
    frames = trace["frames"]
    valid(len(frames)==evidence["verified_joint_steps"]==int(episode["observed_steps"]),
          "Guided trace length differs from the recorded completion step")
    for percent in (90,95,99,100):
        first_hit = next((f["t"] for f in frames if f["coverage"] >= percent/100),None)
        valid(first_hit==int(episode[f"hit_{percent}"]) and int(episode[f"hit_{percent}_censored"])==0,
              f"Guided trace disagrees with first delivery of {percent}%")
    metrics = replay_episode(trace)
    valid(set(metrics)==set(trace["final_metrics"]) and metrics["complete"]==1,
          "Incomplete guided replay metrics")
    for key,value in metrics.items():
        valid(np.isclose(value,float(episode[key]),rtol=0,atol=1e-8) and
              np.isclose(value,evidence[key],rtol=0,atol=1e-8),
              f"Guided replay disagrees with archived {key}")
    return {"map":map_id,"seed":seed,"verified_joint_steps":len(frames),
            "artifact_sha256":file_hash(archive),"checkpoint_sha256":file_hash(checkpoint),
            "terrain_sha256":digest(grid)}


def inspect():
    suites = map_ids()
    first = {ids[0]:name for name,ids in suites.items()}
    counts, endpoint_digests = {}, {}
    for family,(pattern,n_files,multiplicity) in FILES.items():
        files = sorted((OUT/family).glob(pattern))
        valid(len(files)==n_files,f"{family}: expected {n_files} files, found {len(files)}")
        n_rows = 0
        for path in files:
            raw = rows(path)
            name = first[raw[0]["map_hash"]]
            ids = suites[name]
            if family=="hybrid":
                scale = path.parent.parent.name
                valid(name==("confirm16" if scale=="base" else "confirm64"),
                      f"Hybrid confirmation scale mismatch: {path}")
            valid(len(raw)==len(ids)*multiplicity,f"Row count: {path}")
            hit = Counter()
            for row in raw:
                mid = int(row["map"])
                valid(row["map_hash"]==ids[mid],f"Misaligned terrain: {path}")
                a,c = float(row["coverage_auc"]),float(row["coverage"])
                valid(0<=a<=c+1e-8 and c<=1,f"Impossible coverage: {path}")
                hit[mid] += 1
            valid(set(hit)==set(range(len(ids))) and set(hit.values())=={multiplicity},
                  f"Incomplete map pairing: {path}")
            n_rows += len(raw)
            endpoint_digests[path.relative_to(OUT).as_posix()] = file_hash(path)
        counts[family] = n_rows
    selected = inspect_runs()
    return {"new_training_runs":len(selected),"joint_training_steps":1048576*len(selected),
            "unique_new_maps":sum(map(len,suites.values())),"families":counts,
            "recorded_endpoint_rows_including_reused_controls":sum(counts.values()),
            "checkpoints":selected,"endpoint_sha256":endpoint_digests,"guided_trace":verify_guided_trace()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    index = inspect()
    path = OUT/"verified.json"
    if args.write:
        path.write_text(json.dumps(index,indent=2)+"\n")
    else:
        valid(index==json.loads(path.read_text()),"Release index does not match saved data")
    print(json.dumps({k:v for k,v in index.items() if k not in ("checkpoints","endpoint_sha256")},indent=2))


if __name__=="__main__":
    main()
