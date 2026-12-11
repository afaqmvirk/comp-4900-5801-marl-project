"""Refit the published 64×64 planner-guided MAPPO and preserve exact initial actors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn

from . import hybrid
from .learn import save_atomic
from .maps import load_pool


ROOT = Path("results/decision")
SEEDS = (137, 263, 389, 521, 653, 787, 919, 1051)
STEPS = 1048576
EVAL_STEPS = tuple(range(0, STEPS + 1, 131072))
TRAINING_SOURCES = ("lunar/hybrid.py", "lunar/learn.py", "lunar/env.py", "lunar/maps.py", "lunar/evaluate.py",
                    "native/bridge.cpp", "native/features.cpp", "native/features.hpp", "native/sim.cpp", "native/sim.hpp")


def directory(seed):
    if seed not in SEEDS:
        raise ValueError("Seed is not part of the decision study")
    return ROOT / "runs" / str(seed)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tensor_digest(state):
    """Hash names, shapes, dtype and contiguous values independently of .pt serialization."""
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        data = value.detach().contiguous().cpu().numpy()
        header = json.dumps([name, list(data.shape), str(data.dtype)], separators=(",", ":")).encode()
        h.update(len(header).to_bytes(8, "big"))
        h.update(header)
        h.update(data.tobytes())
    return h.hexdigest()


def recreated_initial(seed):
    # The original generator is seeded before constructing the actor; the
    # collector draws its initial map indices with separate NumPy generators.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return hybrid.GuidedActor(64).eval()


def fit(seed):
    torch.set_num_threads(1)
    out = directory(seed)
    if (out / "complete.json").is_file():
        return inspect_run(seed)
    expected = tensor_digest(recreated_initial(seed).state_dict())
    captured = []

    def save_before_first_forward(module, args):
        if not captured and isinstance(module, hybrid.GuidedActor):
            state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
            if tensor_digest(state) != expected:
                raise ValueError("Observed actor initialization differs from reconstruction")
            save_atomic(dict(actor=state, hidden=64, steps=0, scale="large", q=32,
                             seed=seed, state_sha256=expected), out / "initial.pt")
            captured.append(expected)
            hook.remove()

    hook = nn.modules.module.register_module_forward_pre_hook(save_before_first_forward)
    try:
        hybrid.train("large", seed, output=out, steps=STEPS)
    finally:
        hook.remove()
    if captured != [expected]:
        raise RuntimeError("The initial actor was not captured")
    return inspect_run(seed)


def load_policy(seed, trained=True):
    """Return the trained validation winner or its paired, captured initial actor."""
    path = directory(seed) / ("best.pt" if trained else "initial.pt")
    policy, model = hybrid.load(path)
    if (model["seed"], model["scale"], model["q"]) != (seed, "large", 32):
        raise ValueError(f"Incorrect checkpoint identity: {path}")
    return policy


def inspect_run(seed):
    out = directory(seed)
    complete = json.loads((out / "complete.json").read_text())
    provenance = json.loads((out / "run.json").read_text())
    cfg = hybrid.config("large", seed, out)
    saved_cfg = provenance["config"].copy()
    expected_cfg = asdict(cfg)
    for name in ("output", "train_pool", "val_pool"):
        saved_cfg[name] = saved_cfg[name].replace("\\", "/")
        expected_cfg[name] = expected_cfg[name].replace("\\", "/")
    if saved_cfg != expected_cfg or complete["joint_steps"] != STEPS or complete["seed"] != seed:
        raise ValueError(f"Training identity differs for seed {seed}")
    if provenance["planner_qs"] != [4, 32, 128] or provenance["nominal_logit_prior"] != 1.5:
        raise ValueError(f"Planner support or prior changed for seed {seed}")

    with (out / "validation.csv").open(newline="") as f:
        curve = list(csv.DictReader(f))
    if tuple(int(r["steps"]) for r in curve) != EVAL_STEPS:
        raise ValueError(f"Validation schedule differs for seed {seed}")
    winner = max(curve[1:], key=lambda r: float(r["coverage_auc"]))
    with (out / "training.csv").open(newline="") as f:
        final_steps = int(list(csv.DictReader(f))[-1]["steps"])
    checkpoints = {stage: torch.load(out / f"{stage}.pt", map_location="cpu", weights_only=True)
                   for stage in ("initial", "best", "last")}
    if final_steps != STEPS or checkpoints["last"]["steps"] != STEPS:
        raise ValueError(f"Incomplete run for seed {seed}")
    if (checkpoints["best"]["steps"], checkpoints["best"]["validation_auc"]) != (
            int(winner["steps"]), float(winner["coverage_auc"])):
        raise ValueError(f"Selected actor differs from the earliest best validation checkpoint for seed {seed}")
    for model in checkpoints.values():
        if (model["seed"], model["scale"], model["q"], model["hidden"]) != (seed, "large", 32, cfg.hidden):
            raise ValueError(f"Checkpoint contains incompatible metadata for seed {seed}")
    initial_sha = tensor_digest(checkpoints["initial"]["actor"])
    if (initial_sha != checkpoints["initial"]["state_sha256"]
            or initial_sha != tensor_digest(recreated_initial(seed).state_dict())):
        raise ValueError(f"Cannot reconstruct initial parameters for seed {seed}")
    return {
        "seed": seed, "joint_steps": STEPS, "selection_step": int(winner["steps"]),
        "initial_validation_auc": float(curve[0]["coverage_auc"]),
        "selected_validation_auc": float(winner["coverage_auc"]),
        "pool_sha256": provenance["map_sha256"],
        "file_sha256": {s: sha256(out/f"{s}.pt") for s in checkpoints},
        "actor_state_sha256": {s: tensor_digest(model["actor"]) for s, model in checkpoints.items()},
    }


def worker(seed):
    out = directory(seed)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    cmd = [sys.executable, "-m", "lunar.decision_train", "fit", "--seed", str(seed)]
    with (out / "console.txt").open("a", encoding="utf-8") as stream:
        subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    print(f"Completed seed {seed}", flush=True)


def store_manifest(path, contents):
    if path.exists():
        if json.loads(path.read_text()) != contents:
            raise ValueError(f"Existing training evidence differs from the current runs: {path}")
    else:
        path.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


def seal():
    torch.set_num_threads(1)
    records = [inspect_run(seed) for seed in SEEDS]
    if len({r["actor_state_sha256"]["initial"] for r in records}) != len(SEEDS):
        raise ValueError("Two independent training seeds have the same initial actor")
    reference_path = hybrid.ROOT / "runs" / "large" / "11" / "run.json"
    original = json.loads(reference_path.read_text())
    source = {k.replace("\\", "/"): v for k, v in original["source_sha256"].items()}
    validation = load_pool("data/val64.npz")
    replayed = {}
    for record in records:
        seed = record["seed"]
        metadata = json.loads((directory(seed) / "run.json").read_text())
        new_hashes = {k.replace("\\", "/"): v for k, v in metadata["source_sha256"].items()}
        if any(new_hashes[k] != source[k] for k in TRAINING_SOURCES):
            raise ValueError(f"Training sources differ from the published 64-grid experiment at seed {seed}")
        if metadata["map_sha256"] != original["map_sha256"]:
            raise ValueError(f"Map inputs differ from the published 64-grid experiment at seed {seed}")
        cfg = hybrid.config("large", seed, directory(seed))
        replay = hybrid.validation(load_policy(seed, trained=False), validation, cfg, q=32)
        if replay["coverage_auc"] != record["initial_validation_auc"]:
            raise ValueError(f"Initial actor does not reproduce the logged step-zero validation area at seed {seed}")
        replayed[str(seed)] = replay["coverage_auc"]
    content = {"seeds": list(SEEDS), "total_joint_steps": STEPS*len(SEEDS),
               "validation_steps": list(EVAL_STEPS[1:]), "runs": records}
    path = ROOT / "training_seal.json"
    store_manifest(path, content)
    store_manifest(ROOT / "training_reproduction.json",
                   {"seal_sha256": sha256(path), "reference": reference_path.as_posix(),
                    "original_training_sources": {k:source[k] for k in TRAINING_SOURCES},
                    "replayed_initial_validation_auc": replayed})
    print(f"Sealed {len(records)} trained/initial pairs at {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "fit", "seal"))
    p.add_argument("--workers", type=int, choices=(1,2,3,4), default=2)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.action == "fit":
        if a.seed is None:
            p.error("fit requires --seed")
        fit(a.seed)
        return
    if a.action == "train":
        with ThreadPoolExecutor(max_workers=a.workers) as workers:
            list(workers.map(worker, SEEDS))
    seal()


if __name__ == "__main__":
    main()
