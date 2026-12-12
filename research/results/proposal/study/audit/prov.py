"""Checks 4, 5 and 7: sidecars, checkpoints, steps, seeds, derivation, map disjointness, CSV sanity."""
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import D, P, R, S, sha_file, sha_norm  # noqa: E402

problems = []


def flag(msg):
    problems.append(msg)
    print("PROBLEM:", msg)


def mtime(p):
    return dt.datetime.fromtimestamp(Path(p).stat().st_mtime)


STEPS = 8388608
EP = S / "episodes"

# ------------------------------------------------------------------ expected episode files
expected = {}
for arm, a in P["arms"].items():
    for st in a["settings"]:
        for seed in D["seeds"][arm]:
            expected[(st, f"{arm}-{seed}")] = ("learned", arm, seed)
for hand, h in P["hands"].items():
    for st in h["settings"]:
        expected[(st, f"hand-{hand}")] = ("hand", hand, None)
present = {(p.parent.name, p.stem) for p in EP.glob("*/*.csv")}
present_json = {(p.parent.name, p.stem) for p in EP.glob("*/*.json")}
print(f"expected episode files: {len(expected)}; csv present: {len(present)}; json present: {len(present_json)}")
for k in sorted(set(expected) - present):
    flag(f"missing episode csv {k}")
for k in sorted(present - set(expected)):
    flag(f"unexpected episode csv {k}")
for k in sorted(set(expected) - present_json):
    flag(f"missing sidecar {k}")
other = [p for p in EP.rglob("*") if p.is_file() and p.suffix not in (".csv", ".json")]
if other:
    flag(f"other files in episodes: {other}")


def expected_env(setting, arm):
    s = P["settings"][setting]
    comm = s.get("comm") or (P["arms"][arm].get("comm") if arm else None) or "broadcast"
    return {"team_size": s["team"], "peer": comm != "lander_only", "auto_send": comm == "auto",
            "blackout": bool(s.get("blackout", False))}


# ------------------------------------------------------------------ map files
map_sha = {}
for suite in P["suites"]:
    f = S / "maps" / f"{suite}.npz"
    map_sha[suite] = sha_file(f)
    with np.load(f, allow_pickle=False) as z:
        keys, arr = list(z.keys()), z["maps"]
    info = D["maps"][suite]
    ok = (map_sha[suite] == info["sha256"] and list(arr.shape) == info["shape"]
          and abs(float((arr == 1).mean()) - info["hazard_realized"]) < 1e-12
          and info["split"] == D["splits"][suite] and arr.shape[0] == P["suites"][suite]["maps"]
          and arr.shape[1] == P["suites"][suite]["side"])
    print(f"map file {suite:9s} keys={keys} shape={arr.shape} dtype={arr.dtype} sha matches derived: {ok}")
    if not ok:
        flag(f"map file {suite} does not match derived.json/protocol")

# ------------------------------------------------------------------ sidecars
ckpt_sha = {}
for arm in P["arms"]:
    for seed in D["seeds"][arm]:
        ckpt_sha[(arm, seed)] = sha_file(S / "runs" / arm / str(seed) / "best.pt")
stalled_sha = sha_file(S / "stalled" / "F-cnn-3106819" / "run" / "best.pt")
print("stalled F-cnn 3106819 best.pt sha:", stalled_sha[:16], " rerun best.pt sha:", ckpt_sha[("F-cnn", 3106819)][:16])
sidecar_keys = defaultdict(int)
for (st, name), (kind, who, seed) in sorted(expected.items()):
    j = EP / st / f"{name}.json"
    if not j.exists():
        continue
    sc = json.loads(j.read_text(encoding="utf-8"))
    sidecar_keys[(kind, tuple(sorted(sc)))] += 1
    suite = P["settings"][st]["suite"]
    if sc.get("draw_seed") != D["draw_seed"]:
        flag(f"{st}/{name} draw_seed {sc.get('draw_seed')}")
    if sc.get("maps_sha256") != map_sha[suite] or sc.get("maps_sha256") != D["maps"][suite]["sha256"]:
        flag(f"{st}/{name} maps_sha256 mismatch")
    if sc.get("setting") != P["settings"][st]:
        flag(f"{st}/{name} setting {sc.get('setting')} != protocol {P['settings'][st]}")
    if sc.get("env") != expected_env(st, who if kind == "learned" else None):
        flag(f"{st}/{name} env {sc.get('env')} != expected {expected_env(st, who if kind == 'learned' else None)}")
    if kind == "learned":
        if sc.get("checkpoint_sha256") != ckpt_sha[(who, seed)]:
            flag(f"{st}/{name} checkpoint_sha256 {sc.get('checkpoint_sha256', '')[:12]} != best.pt {ckpt_sha[(who, seed)][:12]}")
        if sc.get("checkpoint_sha256") == stalled_sha:
            flag(f"{st}/{name} uses the STALLED checkpoint")
        if mtime(EP / st / f"{name}.csv") < mtime(S / "runs" / who / str(seed) / "best.pt"):
            flag(f"{st}/{name} csv older than its best.pt")
    else:
        if sc.get("hand") != P["hands"][who]:
            flag(f"{st}/{name} hand spec differs from protocol")
print("sidecar key sets:", dict(sidecar_keys))
fc = sorted((mtime(EP / st / "F-cnn-3106819.csv"), st) for st in P["arms"]["F-cnn"]["settings"])
print("F-cnn-3106819 csv mtimes:", fc[0][0].strftime("%H:%M:%S"), "to", fc[-1][0].strftime("%H:%M:%S"),
      "; rerun best.pt written", mtime(S / "runs/F-cnn/3106819/best.pt").strftime("%H:%M:%S"),
      "; stalled best.pt written", mtime(S / "stalled/F-cnn-3106819/run/best.pt").strftime("%H:%M:%S"))

# ------------------------------------------------------------------ runs: seeds, steps, configs, code hashes
frozen_raw = {f: sha_norm(R / f) for f in P["code_sha256"]}
for f, h in P["code_sha256"].items():
    if frozen_raw[f] != h:
        flag(f"frozen code hash differs now: {f}")
pool_sha = {p: sha_file(R / p) for p in ("data/train64.npz", "data/val64.npz", "results/proposal/pools/train32.npz",
                                         "results/proposal/pools/val32.npz")}
try:
    import torch
except ImportError:
    torch = None
step_summary = defaultdict(set)
for arm, a in P["arms"].items():
    dirs = sorted(int(p.name) for p in (S / "runs" / arm).iterdir() if p.is_dir())
    if dirs != sorted(D["seeds"][arm]):
        flag(f"{arm} seed dirs {dirs} != derived {D['seeds'][arm]}")
    args = a["args"]
    want = {"variant": args[args.index("--variant") + 1],
            "train_pool": args[args.index("--train-pool") + 1] if "--train-pool" in args else "data/train64.npz",
            "val_pool": args[args.index("--val-pool") + 1] if "--val-pool" in args else "data/val64.npz",
            "steps": int(args[args.index("--steps") + 1]), "eval_every": int(args[args.index("--eval-every") + 1])}
    comm = a.get("comm", "broadcast")
    for seed in D["seeds"][arm]:
        d = S / "runs" / arm / str(seed)
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        cfg = run["config"]
        bad = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
        if cfg.get("seed") != seed:
            bad["seed"] = (cfg.get("seed"), seed)
        if cfg.get("peer_off") != (comm == "lander_only") or cfg.get("auto_send") != (comm == "auto"):
            bad["comm"] = (cfg.get("peer_off"), cfg.get("auto_send"), comm)
        if cfg.get("team_size") != 3 or cfg.get("horizon") != 512:
            bad["team/horizon"] = (cfg.get("team_size"), cfg.get("horizon"))
        if a["trainer"] == "learn":
            for k, v in (("batch", 64), ("rollout", 32), ("minibatch", 1024)):
                if cfg.get(k) != v:
                    bad[k] = (cfg.get(k), v)
        if a["trainer"] == "mapnet" and (run.get("coord_rule") is not None or run.get("device") != "cuda"):
            bad["mapnet"] = (run.get("coord_rule"), run.get("device"))
        if run.get("map_sha256") != {"train": pool_sha[want["train_pool"]], "validation": pool_sha[want["val_pool"]]}:
            bad["map_sha256"] = run.get("map_sha256")
        if run.get("git_revision") != D["commit"] and run.get("git_revision") != "88f9f6029696dc8cb680de4d9492360011509a80":
            bad["git_revision"] = run.get("git_revision")
        src = run.get("source_sha256", {})
        changed = [f for f in P["code_sha256"] if src.get(f.replace("/", "\\")) != sha_file(R / f)]
        if changed:
            bad["source_changed_since_training"] = changed
        if bad:
            flag(f"{arm}/{seed} run.json: {bad}")
        with (d / "validation.csv").open(newline="") as f:
            val = list(csv.DictReader(f))
        vsteps = int(float(val[-1]["steps"]))
        tsteps = None
        if (d / "training.csv").exists():
            with (d / "training.csv").open(newline="") as f:
                tr = list(csv.DictReader(f))
            tsteps = int(float(tr[-1]["steps"]))
        comp = json.loads((d / "complete.json").read_text()) if (d / "complete.json").exists() else None
        if comp is not None and (comp.get("seed") != seed or comp.get("joint_steps") != STEPS):
            flag(f"{arm}/{seed} complete.json {comp}")
        if comp is not None and abs(comp["validation_best"] - max(float(r["coverage_auc"]) for r in val)) > 1e-12:
            flag(f"{arm}/{seed} complete.json validation_best != max validation coverage_auc")
        if vsteps != STEPS or (tsteps is not None and tsteps != STEPS):
            flag(f"{arm}/{seed} steps validation={vsteps} training={tsteps}")
        step_summary[arm].add((vsteps, tsteps, comp is not None))
        if torch is not None:
            m = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
            if isinstance(m, dict) and "seed" in m:
                best_row = max(val, key=lambda r: float(r["coverage_auc"]))
                if m.get("seed") != seed or int(m.get("steps", -1)) != int(float(best_row["steps"])):
                    flag(f"{arm}/{seed} best.pt seed/steps {m.get('seed')}/{m.get('steps')} vs best validation row {best_row['steps']}")
                if "validation_auc" in m and abs(m["validation_auc"] - float(best_row["coverage_auc"])) > 1e-9:
                    flag(f"{arm}/{seed} best.pt validation_auc {m['validation_auc']} != best row {best_row['coverage_auc']}")
                if "variant" in m and m["variant"] != want["variant"]:
                    flag(f"{arm}/{seed} best.pt variant {m['variant']}")
            else:
                step_summary[arm + " (best.pt keys)"].add(tuple(sorted(m.keys()))[:8] if isinstance(m, dict) else type(m).__name__)
for k, v in step_summary.items():
    print(f"  {k}: {sorted(v)}")
st_tr = list(csv.DictReader((S / "stalled/F-cnn-3106819/run/training.csv").open(newline="")))
st_val = list(csv.DictReader((S / "stalled/F-cnn-3106819/run/validation.csv").open(newline="")))
print(f"stalled attempt: last training step {st_tr[-1]['steps']}, last validation step {st_val[-1]['steps']}, "
      f"best val {100 * max(float(r['coverage_auc']) for r in st_val):.2f}; rerun validation_best "
      f"{100 * json.loads((S / 'runs/F-cnn/3106819/complete.json').read_text())['validation_best']:.2f}")

# ------------------------------------------------------------------ re-derive splits/seeds/draw
base = hashlib.sha256(f"proposal-study:{D['commit']}:{D['beacon']['randomness']}".encode()).digest()
rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
splits = {name: int(rng.integers(10 ** 6, 10 ** 9)) for name in P["suites"]}
seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
         for arm, a in P["arms"].items()}
draw = int(rng.integers(10 ** 6, 10 ** 9))
print("re-derived splits/seeds/draw match derived.json:", splits == D["splits"], seeds == D["seeds"], draw == D["draw_seed"])
if (splits, seeds, draw) != (D["splits"], D["seeds"], D["draw_seed"]):
    flag("derivation does not reproduce")
print("beacon in derived matches protocol (round/chain/time):",
      all(D["beacon"][k] == P["beacon"][k] for k in ("service", "chain", "round", "round_time_utc")),
      "| round time", D["beacon"]["round_time_utc"], "vs freeze commit", D["commit_time"])

# ------------------------------------------------------------------ check 5: disjointness
def digests(arr):
    a = np.ascontiguousarray(arr.astype(np.uint8))
    return [hashlib.sha256(bytes(str(m.shape), "ascii") + m.tobytes()).hexdigest() for m in a]


def load_maps(p):
    with np.load(p, allow_pickle=False) as z:
        return z["maps"]


test = {s: load_maps(S / "maps" / f"{s}.npz") for s in P["suites"]}
for s, arr in test.items():
    print(f"  test {s}: dtype {arr.dtype} values {np.unique(arr).tolist()}")
pools = {p: load_maps(R / p) for p in pool_sha}
for p, arr in pools.items():
    print(f"  pool {p}: shape {arr.shape} dtype {arr.dtype} values {np.unique(arr).tolist()}")
tset = {s: set(digests(a)) for s, a in test.items()}
pset = {p: set(digests(a)) for p, a in pools.items()}
for s, a in test.items():
    if len(tset[s]) != len(a):
        flag(f"duplicate maps inside test suite {s}")
names = list(tset)
for i, x in enumerate(names):
    for y in names[i + 1:]:
        if tset[x] & tset[y]:
            flag(f"test suites {x} and {y} share {len(tset[x] & tset[y])} maps")
arm_pools = defaultdict(set)
for arm, a in P["arms"].items():
    args = a["args"]
    tp = args[args.index("--train-pool") + 1] if "--train-pool" in args else "data/train64.npz"
    vp = args[args.index("--val-pool") + 1] if "--val-pool" in args else "data/val64.npz"
    for st in a["settings"]:
        arm_pools[P["settings"][st]["suite"]] |= {tp, vp}
for suite, ps in sorted(arm_pools.items()):
    for p in sorted(ps):
        n = len(tset[suite] & pset[p])
        print(f"  {suite:9s} vs {p:36s}: {n} shared maps")
        if n:
            flag(f"{suite} shares {n} maps with {p}")
# broader: every other npz with a 'maps' array under data/ and results/
broad = 0
hits = []
for root in (R / "data", R / "results"):
    for p in root.rglob("*.npz"):
        if (S / "maps") in p.parents:
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                if "maps" not in z:
                    continue
                arr = z["maps"]
        except Exception:
            continue
        broad += 1
        ds = set(digests(arr))
        for s in tset:
            if tset[s] & ds:
                hits.append((s, str(p.relative_to(R)), len(tset[s] & ds)))
print(f"  broader scan: {broad} other npz map files; overlaps with test suites: {hits}")

# ------------------------------------------------------------------ identical maps per setting + CSV sanity (check 7)
METRIC_COLS = ["coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction", "seen",
               "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage"]
by_setting_sha = defaultdict(set)
file_hash = defaultdict(list)
vec_hash = defaultdict(list)
for (st, name) in sorted(expected):
    p = EP / st / f"{name}.csv"
    if not p.exists():
        continue
    sc = json.loads(p.with_suffix(".json").read_text())
    by_setting_sha[st].add(sc["maps_sha256"])
    with p.open(newline="") as f:
        rr = list(csv.DictReader(f))
    header = list(rr[0].keys())
    if header != ["map"] + METRIC_COLS:
        flag(f"{st}/{name} header {header}")
    n_expected = P["settings"][st].get("maps", P["suites"][P["settings"][st]["suite"]]["maps"])
    idx = [int(r["map"]) for r in rr]
    if idx != list(range(n_expected)):
        flag(f"{st}/{name} map column not 0..{n_expected - 1} (rows={len(rr)})")
    vals = np.array([[float(r[c]) for c in METRIC_COLS] for r in rr])
    if not np.isfinite(vals).all():
        flag(f"{st}/{name} has non-finite values: {np.argwhere(~np.isfinite(vals))[:5].tolist()}")
    if len({tuple(v) for v in vals}) != len(vals):
        flag(f"{st}/{name} has duplicated metric rows")
    cov, auc, comp, steps = vals[:, 1], vals[:, 0], vals[:, 2], vals[:, 3]
    if (auc < 0).any() or (auc > 1).any() or (cov < 0).any() or (cov > 1 + 1e-9).any() or not set(np.unique(comp)) <= {0.0, 1.0} \
            or (steps > 512).any() or (auc > cov + 1e-9).any() or ((comp == 0) & (steps < 512)).any():
        flag(f"{st}/{name} out-of-range values")
    file_hash[hashlib.sha256(p.read_bytes()).hexdigest()].append(f"{st}/{name}")
    vec_hash[hashlib.sha256(vals[:, 0].tobytes()).hexdigest()].append(f"{st}/{name}")
for st, shas in by_setting_sha.items():
    if len(shas) != 1:
        flag(f"setting {st} episodes reference {len(shas)} different map files")
print("settings with one shared maps file across all controllers:", sum(len(v) == 1 for v in by_setting_sha.values()),
      "of", len(by_setting_sha))
dups = [v for v in file_hash.values() if len(v) > 1] + [v for v in vec_hash.values() if len(v) > 1]
print("byte-identical csvs or identical coverage_auc vectors across files:", dups)
print("\nTOTAL PROBLEMS:", len(problems))
