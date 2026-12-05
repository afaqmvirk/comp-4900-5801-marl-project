"""Check 5: provenance of new episodes, runs, crashed attempts, seeds."""
import csv
import json
import os
import time
from pathlib import Path

from audit_common import ADD, MAIN, PROTO, DER, MAIN_DER, sha_raw, sha_lf

problems = []
P = lambda *a: print(*a)  # noqa: E731

MAIN_PROTO = json.loads((MAIN / "protocol.json").read_text())
suite_maps = {k: v["maps"] for k, v in MAIN_PROTO["suites"].items()}
map_hash = {s: sha_raw(MAIN / "maps" / f"{s}.npz") for s in suite_maps if (MAIN / "maps" / f"{s}.npz").exists()}

# ---- frozen main-study maps: protocol hash, addendum copy
for s, h in map_hash.items():
    key = f"results/proposal/study/maps/{s}.npz"
    if key in PROTO["input_sha256"] and PROTO["input_sha256"][key] != h:
        problems.append(f"main map {s} differs from frozen hash")
    cp = ADD / "maps" / f"{s}.npz"
    if cp.exists() and sha_raw(cp) != h:
        problems.append(f"addendum map copy {s} differs from main")
P("main map hashes:", {s: h[:12] for s, h in map_hash.items()})
P("addendum map copies:", sorted(p.name for p in (ADD / "maps").iterdir()))

# ---- draw seed
draw = MAIN_DER["draw_seed"]
P("draw_seed main", draw, "addendum derived", DER["draw_seed"])
if DER["draw_seed"] != draw:
    problems.append("addendum derived draw_seed != main")

# ---- expected episode files
expected = set()
for arm, a in PROTO["arms"].items():
    for setting in a["settings"]:
        for seed in DER["seeds"][arm]:
            expected.add((setting, f"{arm}-{seed}"))
found_csv = {(p.parent.name, p.stem) for p in (ADD / "episodes").rglob("*.csv")}
found_json = {(p.parent.name, p.stem) for p in (ADD / "episodes").rglob("*.json")}
other = [p for p in (ADD / "episodes").rglob("*") if p.is_file() and p.suffix not in (".csv", ".json")]
P(f"episodes: expected {len(expected)}, csv {len(found_csv)}, json {len(found_json)}, other files {len(other)}")
for name, s in (("missing csv", expected - found_csv), ("extra csv", found_csv - expected),
                ("missing json", expected - found_json), ("extra json", found_json - expected)):
    if s:
        problems.append(f"{name}: {sorted(s)[:5]}")

ckpt_cache = {}
n_ok = 0
for setting, stem in sorted(expected & found_csv):
    arm, seed = stem.rsplit("-", 1)
    csvp = ADD / "episodes" / setting / f"{stem}.csv"
    side = json.loads(csvp.with_suffix(".json").read_text())
    st = PROTO["settings"][setting]
    ck = ADD / "runs" / arm / seed / "best.pt"
    if ck not in ckpt_cache:
        ckpt_cache[ck] = sha_raw(ck)
    with open(csvp, newline="") as f:
        rows = list(csv.DictReader(f))
    nmaps = st.get("maps", suite_maps[st["suite"]])
    errs = []
    if side.get("draw_seed") != draw:
        errs.append("draw_seed")
    if side.get("checkpoint_sha256") != ckpt_cache[ck]:
        errs.append("checkpoint")
    if side.get("maps_sha256") != map_hash[st["suite"]]:
        errs.append("maps")
    if side.get("setting") != st:
        errs.append(f"setting {side.get('setting')}")
    env = side.get("env", {})
    if env != {"team_size": st["team"], "peer": True, "auto_send": False, "blackout": False}:
        errs.append(f"env {env}")
    if [int(r["map"]) for r in rows] != list(range(nmaps)):
        errs.append(f"maps column/rows {len(rows)} vs {nmaps}")
    if set(side) != {"draw_seed", "maps_sha256", "setting", "env", "checkpoint_sha256"}:
        errs.append(f"sidecar keys {sorted(side)}")
    if errs:
        problems.append(f"{setting}/{stem}: {errs}")
    else:
        n_ok += 1
P(f"episode sidecars fully consistent: {n_ok}/{len(expected)}")

# ---- main-study episodes used by the contrasts: draw seed + frozen hashes
used = set()
for ct in PROTO["contrasts"]:
    for ref in (ct["first"], ct["second"]):
        if ref.startswith("main:"):
            used.add((ct["setting"], ref[5:]))
for _, ref, s in PROTO["combos"][0]["terms"]:
    if ref.startswith("main:"):
        used.add((s, ref[5:]))
nm = 0
for setting, arm in sorted(used):
    for seed in MAIN_DER["seeds"][arm]:
        p = MAIN / "episodes" / setting / f"{arm}-{seed}.csv"
        side = json.loads(p.with_suffix(".json").read_text())
        key = p.relative_to(MAIN.parents[2]).as_posix()
        froz = PROTO["input_sha256"].get(key)
        if side["draw_seed"] != draw or froz is None or sha_lf(p) != froz:
            problems.append(f"main episode {key}: draw {side['draw_seed']} frozen {froz is not None}")
        if side["maps_sha256"] != map_hash[MAIN_PROTO["settings"][setting]["suite"]]:
            problems.append(f"main episode {key} maps hash")
        nm += 1
P(f"main-study episode files used: {nm} (settings/arms {sorted(used)})")

# ---- runs
def argval(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default

P("\nruns:")
for arm, a in PROTO["arms"].items():
    present = sorted(int(p.name) for p in (ADD / "runs" / arm).iterdir())
    if present != sorted(DER["seeds"][arm]):
        problems.append(f"{arm} run dirs {present} != derived {DER['seeds'][arm]}")
    for seed in DER["seeds"][arm]:
        d = ADD / "runs" / arm / str(seed)
        comp = json.loads((d / "complete.json").read_text())
        run = json.loads((d / "run.json").read_text())
        cfg = run["config"]
        with open(d / "validation.csv", newline="") as f:
            vrows = list(csv.DictReader(f))
        with open(d / "training.csv", newline="") as f:
            last_train = None
            for r in csv.DictReader(f):
                last_train = r
        args = a["args"]
        want = {"variant": argval(args, "--variant"), "steps": int(argval(args, "--steps")),
                "eval_every": int(argval(args, "--eval-every")), "seed": seed,
                "team_size": int(argval(args, "--team-size", 3)), "weight": float(argval(args, "--weight", 0.75))}
        if a["trainer"] != "mapnet":
            want.update(train_pool=argval(args, "--train-pool"), val_pool=argval(args, "--val-pool"))
        got = {k: cfg.get(k) for k in want}
        errs = [k for k in want if got[k] != want[k]]
        if comp.get("joint_steps") != 8388608 or comp.get("seed") != seed:
            errs.append(f"complete {comp}")
        if int(float(vrows[-1]["steps"])) != 8388608 or int(float(last_train["steps"])) != 8388608:
            errs.append(f"steps val {vrows[-1]['steps']} train {last_train['steps']}")
        if abs(max(float(r["coverage_auc"]) for r in vrows) - comp["validation_best"]) > 1e-12:
            errs.append("validation_best != max(validation.csv)")
        extra = ""
        if a["module"] == "lunar.addendum_train":
            aa = json.loads((d / "addendum_args.json").read_text())
            if aa != {"weight": want["weight"], "team_size": want["team_size"]}:
                errs.append(f"addendum_args {aa}")
            extra = f"addendum_args={aa}"
        else:
            extra = f"device={run.get('device')} coord_rule={run.get('coord_rule')}"
        if run.get("trainer") not in (None,):
            pass
        if errs:
            problems.append(f"{arm}/{seed}: {errs}")
        P(f"  {arm:13} {seed} variant={cfg['variant']:6} w={cfg['weight']} team={cfg['team_size']} "
          f"steps={comp['joint_steps']} valrows={len(vrows)} trainer={run.get('trainer')} git={run.get('git_revision','')[:7]} "
          f"{extra} {'OK' if not errs else errs}")

# ---- crashed attempts: not used
P("\ncrashed attempts:")
for cd in sorted((ADD / "crashed").iterdir()):
    arm, seed = cd.name.rsplit("-", 1)
    r = cd / "run"
    files = sorted(p.name for p in r.iterdir())
    with open(r / "training.csv", newline="") as f:
        tr = list(csv.DictReader(f))
    maxstep = int(float(tr[-1]["steps"])) if tr else 0
    new = ADD / "runs" / arm / seed
    t_crash = os.path.getmtime(r / "run.json")
    t_new = os.path.getmtime(new / "run.json")
    same_val = sha_raw(r / "validation.csv") == sha_raw(new / "validation.csv")
    has_pt = any(p.endswith(".pt") for p in files)
    P(f"  {cd.name:18} files={files} max train step={maxstep} crashed run.json {time.strftime('%H:%M', time.localtime(t_crash))}"
      f" rerun run.json {time.strftime('%H:%M', time.localtime(t_new))} same validation.csv={same_val} has .pt={has_pt}")
    if same_val or has_pt or t_new <= t_crash or maxstep > 12288:
        problems.append(f"crashed {cd.name} suspicious")
crashed_names = {c.name for c in (ADD / "crashed").iterdir()}
want_crashed = {f"{a}-{s}" for a in ("F-w50", "F-w100") for s in DER["seeds"][a]}
P("crashed set == all ten F-w runs:", crashed_names == want_crashed)

# episodes of F-w arms written after the reruns' best.pt
for arm in ("F-w50", "F-w100"):
    for seed in DER["seeds"][arm]:
        ep = ADD / "episodes" / "std64" / f"{arm}-{seed}.csv"
        bp = ADD / "runs" / arm / str(seed) / "best.pt"
        if os.path.getmtime(ep) < os.path.getmtime(bp):
            problems.append(f"episode {ep.name} older than its checkpoint")

print("\nPROBLEMS:", problems or "none")
