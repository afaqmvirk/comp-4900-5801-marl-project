"""Frozen confirmation for the learning-advantage study (see ADVANTAGE_PROTOCOL.md).

1. protocol.json is committed. `prepare --commit H` only accepts the commit that first added it, refuses
   to run if any confirmation map or derived.json already exists, and derives map splits, learner seeds
   and the per-map action draws from SHA-256(H, drand randomness of the beacon round fixed in protocol.json).
   That round is published after the freeze, so the maps cannot be previewed or re-rolled.
2. train-all trains every learned arm with lunar.advised2 at the derived seeds.
3. evaluate-all scores learned arms, controls and every declared hand rule on the derived maps.
4. analyze tests the arms in the protocol's fixed sequence and writes result.json.
Every subcommand first verifies the frozen code and selection hashes (line endings normalized).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np

OUT = Path(os.environ.get("CONFIRM_OUT", "results/advantage/confirm"))
SMOKE = bool(os.environ.get("CONFIRM_SMOKE"))
PROTOCOL_PATH = "research/results/advantage/confirm/protocol.json"
METRICS = ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction",
           "seen", "relay_cells", "sends", "failed_forward", "attempted_forward", "poi_coverage")


def sha_norm(path):
    """SHA-256 of a file with CRLF normalized to LF, so Windows and Unix checkouts agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def plan():
    return json.loads((OUT / "protocol.json").read_text())


def derived():
    return json.loads((OUT / "derived.json").read_text())


def run_dir(arm, seed):
    return OUT / "runs" / arm / str(seed)


def verify():
    """Refuse to run if any frozen code file, hand selection or the ledger differs from protocol.json."""
    p = plan()
    bad = [f for f, h in p["code_sha256"].items() if sha_norm(f) != h]
    bad += [f"hand:{k}" for k, h in p["hands"].items() if sha_norm(Path(h["path"]) / "selected.json") != h["sha256"]]
    if sha_norm(p["development_ledger"]["path"]) != p["development_ledger"]["sha256"] and not SMOKE:
        bad.append("ledger")
    if bad:
        raise RuntimeError(f"Frozen inputs changed since the protocol was written: {bad}")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def beacon(chain, round_):
    url = f"https://api.drand.sh/{chain}/public/{round_}"
    with urllib.request.urlopen(url, timeout=30) as response:
        data = json.loads(response.read().decode())
    if int(data["round"]) != int(round_):
        raise ValueError("Beacon returned a different round")
    return data["randomness"]


def prepare(commit, beacon_override=None):
    from .advantage import make_suites
    verify()
    if (OUT / "derived.json").exists() or any((OUT / "maps").glob("*.npz")):
        raise FileExistsError("Confirmation maps or derivation already exist; prepare runs exactly once")
    p = plan()
    if SMOKE:
        full = git("rev-parse", commit)
        randomness = beacon_override or "00" * 32
    else:
        first = git("log", "--diff-filter=A", "--format=%H", "--", f":(top){PROTOCOL_PATH}").splitlines()
        full = git("rev-parse", commit)
        if not first or first[-1] != full:
            raise ValueError(f"Commit {full} is not the commit that first added protocol.json ({first[-1:] or 'none'})")
        frozen = git("show", f"{full}:{PROTOCOL_PATH}")
        if json.loads(frozen) != p:
            raise ValueError("protocol.json differs from the freezing commit")
        randomness = beacon(p["beacon"]["chain"], p["beacon"]["round"])
    base = hashlib.sha256(f"confirm:{full}:{randomness}".encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
    splits = {name: int(rng.integers(10 ** 6, 10 ** 9)) for name in p["suites"]}
    pool = np.arange(100000, 1000000)
    seeds = {arm: sorted(int(s) for s in rng.choice(pool, size=spec["seeds"], replace=False))
             for arm, spec in p["learned"].items()}
    draw = int(rng.integers(10 ** 6, 10 ** 9))
    info = make_suites({name: (s["hazard"], splits[name], s["maps"]) for name, s in p["suites"].items()}, OUT / "maps")
    out = {"commit": full, "commit_time": git("show", "-s", "--format=%cI", full),
           "beacon": {**p["beacon"], "randomness": randomness}, "splits": splits, "seeds": seeds,
           "draw_seed": draw, "maps": info, "git_head_at_prepare": git("rev-parse", "HEAD")}
    (OUT / "derived.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("commit", "beacon", "splits", "seeds", "draw_seed")}, indent=2))


def train_all(workers):
    verify()
    p, d = plan(), derived()
    todo = [(arm, s) for arm in p["learned"] for s in d["seeds"][arm] if not (run_dir(arm, s) / "complete.json").exists()]
    for arm, s in todo:
        if run_dir(arm, s).exists():
            raise FileExistsError(f"Partial run at {run_dir(arm, s)}; remove it to restart")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    running = []
    for arm, seed in todo:
        while len([q for q in running if q.poll() is None]) >= workers:
            next(q for q in running if q.poll() is None).wait()
        args = [sys.executable, "-m", "lunar.advised2", "--output", str(run_dir(arm, seed)), "--seed", str(seed),
                *p["learned"][arm]["args"]]
        stream = open(OUT / "logs" / f"train-{arm}-{seed}.log", "w")
        running.append(subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in running]
    failed = [t for t in todo if not (run_dir(*t) / "complete.json").exists()]
    if failed or any(codes):
        raise RuntimeError(f"Training failed for {failed}")


def load_learned(arm, seed):
    import torch
    model = torch.load(run_dir(arm, seed) / "best.pt", map_location="cpu", weights_only=False)
    if model.get("advice") == "coord":
        from .coord_advised import load
    else:
        from .advised import load
    return load(run_dir(arm, seed) / "best.pt")


def initial_policy(arm, seed):
    """The exact step-zero actor of this training run (same seed, same construction order)."""
    import torch
    from .learn import Policy
    run = json.loads((run_dir(arm, seed) / "run.json").read_text())
    torch.manual_seed(seed)
    if run["advice"] == "coord":
        from .coord_advised import CoordActor
        actor = CoordActor(run["config"]["hidden"], tuple(run["prior_init"]))
    else:
        from .advised import AdvisedActor
        actor = AdvisedActor(run["config"]["hidden"], tuple(run["prior_init"]))
    return Policy(actor.eval())


def env_for(advice, coord, n, horizon):
    if advice == "coord":
        from .coord_advised import CoordAdvisedEnv
        return CoordAdvisedEnv(n, coord=coord, horizon=horizon)
    from .advised import AdvisedEnv
    return AdvisedEnv(n, horizon=horizon)


def sample(weights, u):
    cdf = (weights / weights.sum(axis=-1, keepdims=True)).cumsum(axis=-1)
    cdf[..., -1] = 1.
    return (u[..., None] >= cdf).sum(axis=-1).astype(np.int32)


def probabilities(policy, local, mask):
    import torch
    with torch.no_grad():
        return policy.scores(torch.from_numpy(local), torch.from_numpy(mask)).softmax(-1).numpy().astype(np.float64)


def frequencies(arm, seed, advice, coord, horizon):
    path = run_dir(arm, seed) / "frequencies.json"
    if path.exists():
        return np.array(json.loads(path.read_text())["frequency"])
    from .evaluate import uniforms_for
    from .maps import load_pool
    policy, _ = load_learned(arm, seed)
    maps = load_pool("data/val64.npz")
    chosen, allowed = np.zeros(4), np.zeros(4)
    with env_for(advice, coord, len(maps), horizon) as env:
        env.reset(maps)
        active = np.ones(len(maps), dtype=bool)
        for u in uniforms_for(derived()["draw_seed"] + 1, range(len(maps)), horizon, 3):
            local, mask = env.local()
            actions = sample(probabilities(policy, local, mask), u)
            live = np.repeat(active[:, None], actions.shape[1], axis=1)
            chosen += np.bincount(actions[live], minlength=4)
            allowed += mask[live].sum(axis=0)
            _, done = env.step(actions)
            active &= ~done
            if done.all():
                break
    freq = (chosen / np.maximum(allowed, 1)).tolist()
    path.write_text(json.dumps({"chosen": chosen.tolist(), "allowed": allowed.tolist(), "frequency": freq}, indent=2) + "\n")
    return np.array(freq)


def evaluate(suite, method, arm=None, seed=None, hand=None, horizon=512):
    """method: learned | untrained | freq | hand. Each CSV carries a sidecar of what produced it."""
    from .evaluate import uniforms_for, write_csv
    name = f"hand-{hand}" if method == "hand" else f"{method}-{arm}-{seed}"
    out = OUT / "episodes" / f"{suite}-{horizon}" / f"{name}.csv"
    d = derived()
    maps_path = OUT / "maps" / f"{suite}.npz"
    stamp = {"draw_seed": d["draw_seed"], "maps_sha256": sha_norm(maps_path), "method": method, "arm": arm,
             "seed": seed, "hand": hand}
    if method == "hand":
        stamp["spec_sha256"] = sha_norm(Path(plan()["hands"][hand]["path"]) / "selected.json")
    elif method in ("learned", "freq"):
        stamp["checkpoint_sha256"] = sha_norm(run_dir(arm, seed) / "best.pt")
    if out.exists() and json.loads(out.with_suffix(".json").read_text()) == stamp:
        return out
    maps = np.load(maps_path)["maps"]
    draw = d["draw_seed"]
    rows = []
    if method == "hand":
        from .hand_search import evaluate_spec
        from .advantage import hand_spec
        spec = hand_spec(plan()["hands"][hand]["path"])
        rows = evaluate_spec(spec, maps_path, tuple(range(len(maps))), horizon, draw)
        rows = [{"map": r["map"], **{k: r[k] for k in METRICS}} for r in rows]
    else:
        run = json.loads((run_dir(arm, seed) / "run.json").read_text())
        advice, coord = run["advice"], run.get("coord_rule")
        policy = (load_learned(arm, seed)[0] if method == "learned" else
                  initial_policy(arm, seed) if method == "untrained" else None)
        freq = frequencies(arm, seed, advice, coord, horizon) if method == "freq" else None
        for start in range(0, len(maps), 64):
            ids = list(range(start, min(start + 64, len(maps))))
            with env_for(advice, coord, len(ids), horizon) as env:
                env.reset(maps[ids[0]:ids[-1] + 1])
                for u in uniforms_for(draw, ids, horizon, 3):
                    local, mask = env.local()
                    weights = mask * freq if method == "freq" else probabilities(policy, local, mask)
                    _, done = env.step(sample(weights, u))
                    if done.all():
                        break
                final = env.metrics()
            rows += [{"map": m, **{k: float(final[k][i]) for k in METRICS}} for i, m in enumerate(ids)]
    write_csv(out, rows)
    out.with_suffix(".json").write_text(json.dumps(stamp, indent=2) + "\n")
    return out


def jobs():
    p, d = plan(), derived()
    work = []
    for suite, spec in p["suites"].items():
        work += [(suite, "hand", None, None, h) for h in spec["hands"]]
        for arm in p["learned"]:
            work += [(suite, "learned", arm, s, None) for s in d["seeds"][arm]]
        for arm in p["controls"]:
            work += [(suite, c, arm, s, None) for c in ("untrained", "freq") for s in d["seeds"][arm]]
    return work


def _job(job):
    import torch
    torch.set_num_threads(1)
    return str(evaluate(*job))


def evaluate_all(workers):
    verify()
    p, d = plan(), derived()
    missing = [run_dir(a, s) for a in p["learned"] for s in d["seeds"][a] if not (run_dir(a, s) / "complete.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training runs unfinished, e.g. {missing[0]}")
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(_job, jobs(), chunksize=1):
            print(path, flush=True)


def read_csv(path, metric):
    stamp = json.loads(Path(path).with_suffix(".json").read_text())
    if stamp["draw_seed"] != derived()["draw_seed"]:
        raise ValueError(f"{path} was produced with a different draw")
    with open(path, newline="") as f:
        return np.array([float(r[metric]) for r in csv.DictReader(f)])


def best_hand(suite):
    """The declared hand rule with the highest mean area on this confirmation suite (favours the hand side)."""
    hands = plan()["suites"][suite]["hands"]
    means = {h: float(read_csv(OUT / "episodes" / f"{suite}-512" / f"hand-{h}.csv", "coverage_auc").mean()) for h in hands}
    return max(means, key=means.get), means


def table(suite, name, metric, horizon=512):
    d = derived()
    if name == "hand-best":
        name = f"hand-{best_hand(suite)[0]}"
    if name.startswith("hand-"):
        return read_csv(OUT / "episodes" / f"{suite}-{horizon}" / f"{name}.csv", metric)
    method, arm = name.split(":")
    return np.array([read_csv(OUT / "episodes" / f"{suite}-{horizon}" / f"{method}-{arm}-{s}.csv", metric)
                     for s in d["seeds"][arm]])


def contrast(a, b, rng, boot, low_pct=2.5):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    n_maps = a.shape[1]
    draws = np.empty(boot)
    for i in range(boot):
        maps = rng.integers(0, n_maps, n_maps)
        sa = rng.integers(0, len(a), len(a))
        sb = rng.integers(0, len(b), len(b)) if len(b) > 1 else np.zeros(1, dtype=int)
        draws[i] = a[sa][:, maps].mean() - b[sb][:, maps].mean()
    diff = float(a.mean(0).mean() - b.mean(0).mean())
    return {"difference": diff, "first_mean": float(a.mean()), "second_mean": float(b.mean()),
            "low95": float(np.percentile(draws, 2.5)), "high95": float(np.percentile(draws, 97.5)),
            "low_pct": low_pct, "low": float(np.percentile(draws, low_pct)),
            "high": float(np.percentile(draws, 100 - low_pct)),
            "seeds_ahead": int((a.mean(1) > b.mean()).sum()) if len(a) > 1 else None,
            "seed_differences": (a.mean(1) - b.mean()).tolist() if len(a) > 1 else None,
            "seeds": int(len(a)), "maps": int(n_maps), "maps_ahead": int((a.mean(0) > b.mean(0)).sum())}


def hand_matrix(suite, metric, horizon=512):
    hands = plan()["suites"][suite]["hands"]
    return hands, np.stack([read_csv(OUT / "episodes" / f"{suite}-{horizon}" / f"hand-{h}.csv", metric) for h in hands])


def contrast_best(a, hands, matrix, rng, boot, low_pct):
    """Learned arm against the best declared hand rule, re-chosen inside every bootstrap draw (hand-favouring)."""
    a = np.atleast_2d(a)
    n_maps = a.shape[1]
    draws = np.empty(boot)
    for i in range(boot):
        maps = rng.integers(0, n_maps, n_maps)
        sa = rng.integers(0, len(a), len(a))
        draws[i] = a[sa][:, maps].mean() - matrix[:, maps].mean(1).max()
    means = matrix.mean(1)
    best = int(means.argmax())
    diff = float(a.mean(0).mean() - means[best])
    return {"difference": diff, "first_mean": float(a.mean()), "second_mean": float(means[best]),
            "best_hand": hands[best], "hand_means": dict(zip(hands, means.tolist())),
            "low95": float(np.percentile(draws, 2.5)), "high95": float(np.percentile(draws, 97.5)),
            "low_pct": low_pct, "low": float(np.percentile(draws, low_pct)),
            "high": float(np.percentile(draws, 100 - low_pct)),
            "seeds_ahead": int((a.mean(1) > means[best]).sum()) if len(a) > 1 else None,
            "seed_differences": (a.mean(1) - means[best]).tolist() if len(a) > 1 else None,
            "seeds": int(len(a)), "maps": int(n_maps), "maps_ahead": int((a.mean(0) > matrix[best]).sum())}


def classify(r, tie):
    if r["low"] > 0:
        return "learning ahead"
    if r["high"] < 0:
        return "hand ahead"
    if -tie <= r["low"] and r["high"] <= tie:
        return "practical tie"
    return "no detectable difference"


def decide(rule, rows):
    """Fixed-sequence test over arms; the headline is the least-assisted arm that is substantial."""
    verdicts, headline = {}, None
    for arm in rule["sequence"]:
        cp = [rows[f"{e}-{arm}"] for e in rule["co_primary"]]
        substantial = [r for r in cp if r["passed"]]
        non_inferior = all(rows[f"{e}-{arm}"]["passed"] for e in rule["non_inferiority"])
        controls = all(rows[c]["passed"] for c in rule["required_controls"].get(arm, []))
        classes = {r["id"]: classify(r, rule["tie_band"]) for r in cp}
        classes[f"S1-{arm}"] = classify(rows[f"S1-{arm}"], rule["tie_band"])
        no_loss = all(r["low"] > rule["other_primary_min_low"] for r in cp)
        values = set(classes.values())
        if substantial and no_loss and non_inferior and controls:
            label = "substantial"
        elif "hand ahead" in values and "learning ahead" in values:
            label = "mixed"
        elif "hand ahead" in values:
            label = "hand rule ahead"
        elif "learning ahead" in values and controls:
            label = "advantage (not substantial)"
        elif values == {"practical tie"}:
            label = "practical tie"
        else:
            label = "no detectable difference"
        verdicts[arm] = {"label": label, "endpoint_classes": classes, "substantial_endpoints": [r["id"] for r in substantial],
                         "co_primary_lows_ok": no_loss, "non_inferiority_ok": non_inferior,
                         "required_controls_ok": controls}
        if label != "substantial":
            break
        headline = arm
    return {"headline_arm": headline, "tested_in_sequence": list(verdicts), "arms": verdicts,
            "rule": rule["text"]}


def analyze():
    verify()
    p = plan()
    rng = np.random.default_rng(derived()["draw_seed"])
    rows = []
    for test in p["endpoints"]:
        first = table(test["suite"], test["first"], test["metric"])
        if test["second"] == "hand-best":
            hands, matrix = hand_matrix(test["suite"], test["metric"])
            r = contrast_best(first, hands, matrix, rng, p["bootstrap"], test.get("low_pct", 2.5))
        else:
            r = contrast(first, table(test["suite"], test["second"], test["metric"]), rng, p["bootstrap"],
                         test.get("low_pct", 2.5))
        passed = None
        if any(k in test for k in ("min_difference", "min_low", "min_seeds_fraction")):
            passed = (r["difference"] >= test.get("min_difference", -np.inf) and r["low"] >= test.get("min_low", -np.inf)
                      and (r["seeds_ahead"] is None or r["seeds_ahead"] >= test.get("min_seeds_fraction", 0) * r["seeds"]))
        second = test["second"]
        if second == "hand-best":
            second = f"hand-best={r['best_hand']}"
        rows.append({**test, "second_resolved": second, **r, "passed": passed})
    by_id = {r["id"]: r for r in rows}
    verdict = decide(p["decision"], by_id)
    hands = {suite: best_hand(suite)[1] for suite in p["suites"]}
    means = {}
    for suite, spec in p["suites"].items():
        names = [f"hand-{h}" for h in spec["hands"]] + [f"learned:{a}" for a in p["learned"]]
        names += [f"{c}:{a}" for a in p["controls"] for c in ("untrained", "freq")]
        means[suite] = {n: {m: float(np.mean(table(suite, n, m))) for m in
                            ("coverage_auc", "coverage", "seen", "overlap", "relay_cells", "sends", "poi_coverage")}
                        for n in names}
    result = {"protocol_sha256": sha_norm(OUT / "protocol.json"), "derived_sha256": sha_norm(OUT / "derived.json"),
              "git_head": git("rev-parse", "HEAD"), "code_sha256": p["code_sha256"], "verdict": verdict,
              "hand_means": hands, "endpoints": rows, "means": means}
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in rows:
        mark = "" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
        k = 1 if r["metric"] in ("relay_cells", "sends") else 100
        print(f"{r['id']:14} {r['suite']:8} {r['first']:18} - {r['second_resolved']:22} {k*r['difference']:+7.2f} "
              f"[{k*r['low95']:+.2f}, {k*r['high95']:+.2f}] low@{r['low_pct']}={k*r['low']:+.2f} "
              f"seeds {r['seeds_ahead']}/{r['seeds']} maps {r['maps_ahead']}/{r['maps']} {mark}")
    print("VERDICT:", json.dumps(verdict, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--commit", required=True)
    pr.add_argument("--beacon-override", help="smoke tests only")
    tr = sub.add_parser("train-all")
    tr.add_argument("--workers", type=int, default=18)
    ev = sub.add_parser("evaluate-all")
    ev.add_argument("--workers", type=int, default=18)
    sub.add_parser("analyze")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.action == "prepare":
        if a.beacon_override and not SMOKE:
            raise SystemExit("--beacon-override is only allowed in smoke tests")
        return prepare(a.commit, a.beacon_override)
    if a.action == "train-all":
        return train_all(a.workers)
    if a.action == "evaluate-all":
        return evaluate_all(a.workers)
    if a.action == "verify":
        verify()
        return print("frozen inputs verified")
    return analyze()


if __name__ == "__main__":
    main()
