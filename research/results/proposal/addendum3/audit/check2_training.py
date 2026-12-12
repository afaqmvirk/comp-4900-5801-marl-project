"""Check 2: every run's arguments, the critic's input width, completion, checkpoint selection and training health.

Uses torch only to read checkpoint contents (weights_only=True). No lunar.* imports.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A3, DER, FREEZE, MAIN, MAIN_DER, PROTO, ROOT, Log, sha_norm, sha_raw  # noqa: E402

log = Log("check2_training")
STEPS, EVAL = 8_388_608, 524_288
ROWS = STEPS // EVAL + 1
POOLS = {"64": ("data/train64.npz", "data/val64.npz"),
         "32": ("results/proposal/pools/train32.npz", "results/proposal/pools/val32.npz")}
# The main-study run whose recipe each new arm must match apart from the critic's input (and seed/output).
TWIN = {"F-ippo": "F-full", "F-shared-ippo": "F-shared", "S-shared-ippo": "S-shared"}


def parse_args(args):
    out, i = {}, 0
    while i < len(args):
        out[args[i].lstrip("-").replace("-", "_")] = args[i + 1]
        i += 2
    return out


def critic_width(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["critic"]
    return [v for k, v in sd.items() if k.endswith("weight")][0].shape[1]


# The privileged inputs exist in the main study's runs with a central critic and are absent from its S-ippo.
for arm in ("F-full", "F-shared", "S-full", "S-shared", "S-ippo"):
    widths = {critic_width(MAIN / "runs" / arm / str(s) / "last.pt") for s in MAIN_DER["seeds"][arm]}
    log.check(widths == ({108} if arm == "S-ippo" else {154}), f"main study {arm}: critic input width {sorted(widths)}")

minutes = []
for arm, a in PROTO["arms"].items():
    spec = parse_args(a["args"])
    size = "32" if arm.startswith("S-") else "64"
    twin = TWIN[arm]
    ref = json.loads((MAIN / "runs" / twin / str(MAIN_DER["seeds"][twin][0]) / "run.json").read_text())
    for seed in DER["seeds"][arm]:
        d = A3 / "runs" / arm / str(seed)
        tag = f"{arm}/{seed}"
        run = json.loads((d / "run.json").read_text())
        cfg = run["config"]
        ok = (cfg["variant"] == spec["variant"] and cfg["steps"] == int(spec["steps"]) == STEPS
              and cfg["eval_every"] == int(spec["eval_every"]) == EVAL and cfg["horizon"] == 512
              and (cfg["train_pool"], cfg["val_pool"]) == (spec["train_pool"], spec["val_pool"]) == POOLS[size]
              and cfg["seed"] == seed and cfg["team_size"] == 3 and not cfg["peer_off"] and not cfg["auto_send"]
              and run["comm"] == "broadcast" and run["trainer"] == "lunar.proposal_train"
              and Path(cfg["output"]).as_posix() == f"results/proposal/addendum3/runs/{arm}/{seed}")
        log.check(ok, f"{tag}: run.json matches the arm (variant {cfg['variant']}, {STEPS:,} steps, pools {size}x{size})")
        # Same recipe as the main-study twin; only the variant may differ (ippo vs full: same reward, local critic).
        diff_cfg = {k for k in cfg if cfg[k] != ref["config"].get(k)} - {"seed", "output", "variant"}
        skip = {"config", "source_sha256", "git_revision", "map_sha256", "python", "torch", "numpy", "platform"}
        diff_meta = {k for k in run if k not in skip and run[k] != ref.get(k)}
        want_variant = {"F-ippo": ("ippo", "full"), "F-shared-ippo": ("shared", "shared"), "S-shared-ippo": ("shared", "shared")}
        log.check(not diff_cfg and not diff_meta and (cfg["variant"], ref["config"]["variant"]) == want_variant[arm],
                  f"{tag}: recipe identical to the main study's {twin} run apart from the critic's input",
                  f"config diffs {diff_cfg}, meta diffs {diff_meta}")
        if a["module"] == "lunar.addendum3_train":
            extra = json.loads((d / "addendum3_args.json").read_text())
            log.check(extra == {"variant": "shared", "critic": "local"}, f"{tag}: addendum3_args.json {extra}")
        src = {k.replace("\\", "/"): v for k, v in run["source_sha256"].items()}
        bad = [f for f, h in PROTO["code_sha256"].items() if f in src and not (src[f] == sha_raw(ROOT / f) and sha_norm(ROOT / f) == h)]
        log.check(run["git_revision"] == FREEZE and not bad,
                  f"{tag}: started from {run['git_revision'][:7]}; recorded source hashes = files now = frozen", f"{bad}")
        log.check(run["map_sha256"] == {"train": sha_raw(ROOT / POOLS[size][0]), "validation": sha_raw(ROOT / POOLS[size][1])},
                  f"{tag}: pool hashes")
        # The critic's input: 108 values, i.e. the 46 privileged inputs are gone.
        log.check(critic_width(d / "last.pt") == 108, f"{tag}: critic input width 108 (no privileged inputs)")
        comp = json.loads((d / "complete.json").read_text())
        minutes.append(comp["training_seconds"] / 60)
        with (d / "validation.csv").open(newline="") as f:
            val = list(csv.DictReader(f))
        vsteps = [int(r["steps"]) for r in val]
        vals = np.array([[float(x) for x in r.values()] for r in val])
        log.check(vsteps == [i * EVAL for i in range(ROWS)] and np.isfinite(vals).all(),
                  f"{tag}: validation.csv has {len(val)} finite rows at 0, 524,288, ..., 8,388,608")
        auc = np.array([float(r["coverage_auc"]) for r in val])
        k = 1 + int(np.argmax(auc[1:]))  # step 0 is never saved; the first maximum wins (strict '>')
        best = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
        log.check(best["steps"] == vsteps[k] and math.isclose(best["validation_auc"], auc[k], rel_tol=0, abs_tol=1e-12)
                  and best["seed"] == seed and best["variant"] == cfg["variant"] and best["horizon"] == 512,
                  f"{tag}: best.pt = argmax validation row (step {vsteps[k]:,}, area {100 * auc[k]:.2f}%)")
        log.check(comp["joint_steps"] == STEPS and comp["seed"] == seed
                  and math.isclose(comp["validation_best"], auc[k], abs_tol=1e-12),
                  f"{tag}: complete.json joint_steps {comp['joint_steps']:,}, validation_best = max")
        log.check(last["steps"] == STEPS and math.isclose(last["validation_auc"], auc[-1], abs_tol=1e-12),
                  f"{tag}: last.pt is the final weights at {last['steps']:,}")
        with (d / "training.csv").open(newline="") as f:
            rd = csv.reader(f)
            head = next(rd)
            tr = np.array([[float(x) for x in r] for r in rd])
        col = {h: tr[:, i] for i, h in enumerate(head)}
        log.check(np.array_equal(col["steps"], 2048 * np.arange(1, len(tr) + 1)) and col["steps"][-1] == STEPS
                  and bool(np.isfinite(tr).all()), f"{tag}: training.csv {len(tr)} rows, steps contiguous, all finite")
        lines = (A3 / "logs" / f"train-{arm}-{seed}.log").read_text().splitlines()
        progress = [ln for ln in lines if ln.startswith("proposal ")]
        log.check(len(progress) == ROWS - 1 and len(lines) == len(progress),
                  f"{tag}: log has exactly {ROWS - 1} progress lines and nothing else")
log(f"training minutes per run: min {min(minutes):.1f}, max {max(minutes):.1f}")
log.save()
