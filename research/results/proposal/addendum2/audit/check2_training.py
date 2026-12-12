"""Check 2: every run's arguments, completion, checkpoint selection and training health.

Uses torch only to read best.pt / last.pt metadata (weights_only=True). No lunar.* imports.
"""
import csv
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A2, DER, DERIVE, MAIN, MAIN_DER, PROTO, ROOT, Log, sha_norm, sha_raw  # noqa: E402

log = Log("check2_training")
STEPS, EVAL = 25_165_824, 1_048_576
want_rows = STEPS // EVAL + 1


def parse_args(args):
    out, i = {}, 0
    while i < len(args):
        out[args[i].lstrip("-").replace("-", "_")] = args[i + 1]
        i += 2
    return out


def mtime(p):
    return dt.datetime.fromtimestamp(Path(p).stat().st_mtime)


log.check(int(PROTO["arms"]["L-full"]["args"][PROTO["arms"]["L-full"]["args"].index("--steps") + 1]) == 3 * 8388608,
          "protocol steps = 3 x the main study's 8,388,608")
main_cfg = {}
for arm in ("F-full", "F-shared"):
    p = MAIN / "runs" / arm / str(MAIN_DER["seeds"][arm][0]) / "run.json"
    main_cfg[arm] = json.loads(p.read_text())
summary, starts, ends, minutes = [], [], [], []
for arm, a in PROTO["arms"].items():
    spec = parse_args(a["args"])
    horizon = int(spec.get("horizon", 512))
    for seed in DER["seeds"][arm]:
        d = A2 / "runs" / arm / str(seed)
        tag = f"{arm}/{seed}"
        run = json.loads((d / "run.json").read_text())
        cfg = run["config"]
        ok = (cfg["variant"] == spec["variant"] and cfg["steps"] == int(spec["steps"]) == STEPS
              and cfg["eval_every"] == int(spec["eval_every"]) == EVAL and cfg["horizon"] == horizon
              and cfg["train_pool"] == spec["train_pool"] == "data/train64.npz"
              and cfg["val_pool"] == spec["val_pool"] == "data/val64.npz" and cfg["seed"] == seed
              and cfg["team_size"] == 3 and not cfg["peer_off"] and not cfg["auto_send"] and cfg["batch"] == 64
              and cfg["rollout"] == 32 and run["comm"] == "broadcast" and run["trainer"] == "lunar.proposal_train"
              and Path(cfg["output"]).as_posix() == f"results/proposal/addendum2/runs/{arm}/{seed}")
        log.check(ok, f"{tag}: run.json matches the arm (variant {cfg['variant']}, steps {cfg['steps']:,}, "
                      f"eval {cfg['eval_every']:,}, horizon {cfg['horizon']}, pools train64/val64)")
        # recipe unchanged vs the main study's run of the same reward (only steps/eval/horizon/seed/output differ)
        ref = main_cfg["F-full" if cfg["variant"] == "full" else "F-shared"]
        diff_cfg = {k for k in cfg if cfg[k] != ref["config"].get(k)} - {"seed", "output", "steps", "eval_every", "horizon"}
        skip = {"config", "source_sha256", "git_revision", "map_sha256", "python", "torch", "numpy", "platform"}
        diff_meta = {k for k in run if k not in skip and run[k] != ref.get(k)}
        log.check(not diff_cfg and not diff_meta, f"{tag}: recipe identical to the main study's {cfg['variant']} run "
                  "apart from steps/eval/horizon/seed", f"config diffs {diff_cfg}, meta diffs {diff_meta}")
        # run.json hashes raw bytes; the protocol hashes CRLF->LF-normalised bytes. Some working-tree files are CRLF,
        # so compare run.json to today's raw bytes and today's normalised bytes to the protocol.
        src = {k.replace("\\", "/"): v for k, v in run["source_sha256"].items()}
        bad = [f for f, h in PROTO["code_sha256"].items()
               if not (src.get(f) == sha_raw(ROOT / f) and sha_norm(ROOT / f) == h)]
        crlf = sorted(f for f, h in PROTO["code_sha256"].items() if src.get(f) != h)
        log.check(run["git_revision"] == DERIVE and not bad,
                  f"{tag}: started from {run['git_revision'][:7]}; every frozen code file then = now = frozen "
                  f"(up to line endings)", f"mismatch {bad}")
        if crlf and tag.endswith(str(DER["seeds"]["L-full"][0])):
            log.note(f"files whose raw hash differs from the protocol's only by CRLF line endings: {crlf}")
        log.check(run["map_sha256"] == {"train": sha_raw(ROOT / "data/train64.npz"),
                                        "validation": sha_raw(ROOT / "data/val64.npz")}, f"{tag}: pool hashes")
        # completion
        comp = json.loads((d / "complete.json").read_text())
        minutes.append(comp["training_seconds"] / 60)
        # validation
        with (d / "validation.csv").open(newline="") as f:
            val = list(csv.DictReader(f))
        vsteps = [int(r["steps"]) for r in val]
        vals = np.array([[float(x) for k, x in r.items()] for r in val])
        log.check(vsteps == [i * EVAL for i in range(want_rows)] and np.isfinite(vals).all(),
                  f"{tag}: validation.csv has {len(val)} finite rows at 0, 1,048,576, ..., 25,165,824")
        log.check(all(float(r["episode_steps"]) <= horizon for r in val), f"{tag}: validation horizon {horizon}")
        for r in val:
            if float(r["episode_steps"]) < horizon:
                log.note(f"{tag}: validation at step {int(r['steps']):,} finished {48 * float(r['complete']):.0f} "
                         f"of 48 validation maps (mean episode {float(r['episode_steps']):.2f} ticks)")
        auc = np.array([float(r["coverage_auc"]) for r in val])
        k = 1 + int(np.argmax(auc[1:]))  # step 0 is never saved; first maximum wins (strict '>')
        best = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
        log.check(best["steps"] == vsteps[k] and math.isclose(best["validation_auc"], auc[k], rel_tol=0, abs_tol=1e-12)
                  and best["seed"] == seed and best["variant"] == cfg["variant"] and best["horizon"] == horizon
                  and best["comm"] == "broadcast",
                  f"{tag}: best.pt = argmax validation row (step {vsteps[k]:,}, area {100 * auc[k]:.2f}%)",
                  f"best.pt says step {best['steps']}, auc {best['validation_auc']}")
        ties = int((auc[1:] == auc[k]).sum())
        if ties > 1:
            log.note(f"{tag}: {ties} validation rows tie at the maximum")
        log.check(comp["joint_steps"] == STEPS and comp["seed"] == seed
                  and math.isclose(comp["validation_best"], auc[k], abs_tol=1e-12),
                  f"{tag}: complete.json joint_steps {comp['joint_steps']:,}, validation_best = max", "")
        log.check(last["steps"] == STEPS and math.isclose(last["validation_auc"], auc[-1], abs_tol=1e-12)
                  and "critic" in last, f"{tag}: last.pt is the final weights at {last['steps']:,}")
        # training.csv health
        with (d / "training.csv").open(newline="") as f:
            rd = csv.reader(f)
            head = next(rd)
            tr = np.array([[float(x) for x in r] for r in rd])
        col = {h: tr[:, i] for i, h in enumerate(head)}
        steps_ok = np.array_equal(col["steps"], 2048 * np.arange(1, len(tr) + 1)) and col["steps"][-1] == STEPS
        finite = bool(np.isfinite(tr).all())
        log.check(steps_ok and finite and len(tr) == STEPS // 2048,
                  f"{tag}: training.csv {len(tr)} rows, steps 2048..{int(col['steps'][-1]):,} contiguous, all finite")
        summary.append((tag, comp["training_seconds"] / 60, vsteps[k], 100 * auc[k], 100 * auc[-1],
                        float(col["entropy"][:64].mean()), float(col["entropy"][-64:].mean()),
                        float(col["approx_kl"].max()), float(col["clip_fraction"].max()),
                        float(col["value_loss"].max()), float(col["lr"][-1]), float(col["team"][-512:].mean())))
        # logs
        lines = (A2 / "logs" / f"train-{arm}-{seed}.log").read_text().splitlines()
        pat = re.compile(rf"^proposal {cfg['variant']}/broadcast {seed} step (\d+) area ([\d.]+) best ([\d.]+)$")
        m = [pat.match(x) for x in lines]
        good = all(m) and len(m) == want_rows - 1
        if good:
            run_best = -1
            for i, mm in enumerate(m, start=1):
                step, area, bst = int(mm.group(1)), float(mm.group(2)), float(mm.group(3))
                run_best = max(run_best, auc[i])
                good &= step == vsteps[i] and abs(area - auc[i]) < 6e-5 and abs(bst - run_best) < 6e-5
        log.check(good, f"{tag}: log has exactly {len(lines)} progress lines matching validation.csv, nothing else",
                  "" if good else "\n".join(lines[:3] + lines[-3:]))
        starts.append(mtime(d / "run.json"))
        ends.append(mtime(d / "complete.json"))

log("\nrun | minutes | best step | best val area % | final val area % | entropy first/last 64 | max KL | "
    "max clip frac | max value loss | final lr | team reward (last 512 updates)")
for s in summary:
    log(f"{s[0]:18} {s[1]:6.1f} {s[2]:>11,} {s[3]:6.2f} {s[4]:6.2f}  {s[5]:.3f}/{s[6]:.3f}  {s[7]:.4f} {s[8]:.3f} "
        f"{s[9]:8.3f} {s[10]:.2e} {s[11]:8.3f}")
log(f"\ntraining minutes: min {min(minutes):.1f}, max {max(minutes):.1f} (report says 76-83)")
log.check(round(min(minutes)) == 76 and round(max(minutes)) == 83, "report's 76-83 minutes matches complete.json")
log(f"run.json written between {min(starts):%H:%M:%S} and {max(starts):%H:%M:%S} (local); "
    f"complete.json between {min(ends):%H:%M:%S} and {max(ends):%H:%M:%S}")
log.check((max(starts) - min(starts)).total_seconds() < 120, "all 20 runs started within 2 minutes (one launch, all in parallel)")
wall = [(e - s).total_seconds() / 60 for s, e in zip(starts, ends)]
log(f"wall-clock run.json->complete.json minutes: {min(wall):.1f}-{max(wall):.1f}")
ev = A2 / "episodes"
first_ep = min(mtime(p) for p in ev.glob("*/*.csv"))
log.check(first_ep > max(ends), "every episode file was written after the last run finished",
          f"first episode {first_ep:%H:%M:%S}, last complete.json {max(ends):%H:%M:%S}")
log.note(f"train-all.log size {(A2 / 'train-all.log').stat().st_size} bytes (empty = no exception from train-all); "
         f"logs dir holds {len(list((A2 / 'logs').glob('*.log')))} files")
# working-tree changes while the runs were training (reflog), and what they removed from research/
from common import git  # noqa: E402
lo, hi = min(starts), max(ends)
moves = []
for line in git("reflog", "--date=iso").splitlines():
    stamp = re.search(r"HEAD@\{(.+?)\}", line).group(1)
    when = dt.datetime.fromisoformat(stamp.replace(" -0500", "-05:00")).replace(tzinfo=None)
    if lo <= when <= hi:
        moves.append(line)
log("reflog entries while training ran:\n  " + "\n  ".join(reversed(moves)))
gone = git("diff", "--name-status", DERIVE, "9e8b496", "--", "research").splitlines()
log.note(f"checking out 9e8b496 (fair-retest) mid-training removed these tracked research/ files until HEAD moved "
         f"to b21ec4a ~65 s later: {gone}. The 20 trainer processes had already loaded their code, pools and native "
         "library and do not read these files; train-all only polls exit codes. No effect on the runs, but the "
         "working tree did not stay on the frozen tree throughout.")
# best checkpoint positions
pos = {}
for t, _, bstep, *_ in summary:
    pos.setdefault(t.split("/")[0], []).append(bstep // EVAL)
log(f"best checkpoint position (x 1,048,576 steps) by arm: {pos}")
log.save()
