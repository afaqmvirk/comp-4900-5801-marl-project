"""Record real 1,024-step test episodes of the second addendum so the final film can replay them.

The film's other replays come from lunar.film_traces (main study, 512 steps). This module applies the same map and
seed rules to the second addendum's long-mission setting (std64long) and re-runs those test episodes exactly as
lunar.addendum2_study.evaluate_job ran them: same environment and env_args, the setting's horizon, the main study's
action draw (lunar.evaluate.uniforms_for), the whole 64-map chunk holding the map, CPU. Every final metric is compared
with the frozen test CSV row, every trace is checked by lunar.replay_check.verify, and the film trace is built by
lunar.film_traces.replay in the same schema. Frozen study files are only read.

Run from research/, after lunar.film_traces (which rewrites the film's traces/index.json):
  python -m lunar.film_traces_long
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import addendum2_study  # noqa: F401  (points proposal_study at results/proposal/addendum2 before film_traces)
from . import film_traces as ft
from .addendum2_study import ps
from .replay_check import DIRECTIONS, verify

SETTING = "std64long"
GROUP = ["hand:relay64", "hand:best64", "H-full", "H-shared"]
EXPORT = {"hand:best64": "Tuned heuristic", "H-shared": "MAPPO · shared team reward",
          "H-full": "MAPPO · difference rewards + shaping"}
OUT = Path("results/proposal/film/long")
MAP_RULE = ("Among the 256 std64long test maps, the map index m minimizing the sum over controllers c of "
            "((x[c,m] - mean_c) / sd_c)^2, where x[c,m] is controller c's frozen test coverage_auc on map m (averaged "
            "over its 5 seeds for a learned arm) and mean_c, sd_c are the mean and population standard deviation over "
            "the maps. Controllers: hand:relay64, hand:best64, H-full, H-shared. Ties go to the lowest index. "
            "(lunar.film_traces's rule, applied to the second addendum's long missions.)")
SEED_RULE = ("Each learned arm uses the seed whose mean std64long test coverage_auc is closest to the arm's mean over "
             "its 5 seeds (ties go to the lower seed).")


def name_of(controller, seed=None):
    return f"hand-{controller[5:]}" if controller.startswith("hand:") else f"{controller}-{seed}"


def auc(name):
    with ps.episode_path(SETTING, name).open(newline="") as f:
        return np.array([float(r["coverage_auc"]) for r in csv.DictReader(f)])


def select():
    d = ps.derived()
    per_seed = {arm: {s: auc(name_of(arm, s)) for s in d["seeds"][arm]} for arm in GROUP if not arm.startswith("hand:")}
    x = np.stack([auc(name_of(c)) if c.startswith("hand:") else np.mean(list(per_seed[c].values()), 0) for c in GROUP])
    z = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    score = (z * z).sum(0)
    m = int(np.argmin(score))
    seeds = {}
    for arm, runs in per_seed.items():
        means = {s: float(v.mean()) for s, v in runs.items()}
        mean = float(np.mean(list(means.values())))
        seeds[arm] = {"seed": min(means, key=lambda s: (abs(means[s] - mean), s)), "arm_auc": mean,
                      "per_seed": {str(s): v for s, v in means.items()}}
    episodes = [{"id": f"{SETTING}-m{m}-{name_of(c, seeds.get(c, {}).get('seed'))}", "controller": c, "label": label,
                 "seed": seeds.get(c, {}).get("seed"), "map": m, "name": name_of(c, seeds.get(c, {}).get("seed")),
                 "hand": c[5:] if c.startswith("hand:") else None, "arm": None if c.startswith("hand:") else c}
                for c, label in EXPORT.items()]
    out = {"map_rule": MAP_RULE, "seed_rule": SEED_RULE,
           "map": {"map_index": m, "score": float(score[m]), "median_score": float(np.median(score)),
                   "controllers": {c: {"coverage_auc": float(x[k, m]), "map_mean": float(x[k].mean())}
                                   for k, c in enumerate(GROUP)}},
           "seeds": seeds, "episodes": episodes}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{SETTING}: map {m} (score {score[m]:.3f}, median over maps {np.median(score):.3f}); seeds "
          + ", ".join(f"{a} {v['seed']}" for a, v in seeds.items()))
    return out


def stamp_matches(ep, horizon, kw):
    """The stored test CSV must have been made from exactly these inputs (addendum2_study.evaluate_job)."""
    p, d = ps.plan(), ps.derived()
    s = p["settings"][SETTING]
    stamp = {"draw_seed": d["draw_seed"], "maps_sha256": ps.sha_norm(ps.OUT / "maps" / f"{s['suite']}.npz"),
             "setting": s, "horizon": horizon, "env": kw}
    if ep["arm"]:
        stamp["checkpoint_sha256"] = ps.sha_norm(ps.run_dir(ep["arm"], ep["seed"]) / "best.pt")
    else:
        stamp["hand"] = p["hands"][ep["hand"]]
    stored = json.loads(ps.episode_path(SETTING, ep["name"]).with_suffix(".json").read_text())
    if stored != stamp:
        raise ValueError(f"{ep['id']}: the stored test CSV was made from other inputs")


def test_row(ep):
    with ps.episode_path(SETTING, ep["name"]).open(newline="") as f:
        row = list(csv.DictReader(f))[ep["map"]]
    if int(row["map"]) != ep["map"]:
        raise ValueError(f"{ep['id']}: CSV row order")
    return {"map": ep["map"], **{k: float(row[k]) for k in ps.METRICS}}


def run_episode(ep):
    from .evaluate import uniforms_for
    p, d = ps.plan(), ps.derived()
    s, maps, pool = ps.setting_maps(SETTING)
    horizon, draw, m = int(s["horizon"]), d["draw_seed"], ep["map"]
    kw = ps.env_args(SETTING, ep["arm"])
    stamp_matches(ep, horizon, kw)
    start = m // ft.CHUNK * ft.CHUNK
    chunk, lane, ckpt = maps[start:start + ft.CHUNK], m - start, None
    if ep["hand"]:
        h = p["hands"][ep["hand"]]
        if h["kind"] == "relay":
            from .env import BatchEnv
            env, q = BatchEnv(len(chunk), horizon=horizon, **kw), int(h["q"])

            def act(t):
                return env.heuristic(q)
        else:
            from .env_coord import CoordBatchEnv
            from .hand_coord import params
            prm = params(json.loads(Path(h["spec"]).read_text())["winner"])
            env = CoordBatchEnv(len(chunk), horizon=horizon, **kw)

            def act(t):
                return env.coord(prm)
    else:
        if p["arms"][ep["arm"]]["trainer"] != "proposal_train":
            raise NotImplementedError(ep["arm"])
        from .advised import AdvisedEnv, load
        ckpt = ps.run_dir(ep["arm"], ep["seed"]) / "best.pt"
        policy = load(ckpt)[0]
        draws = uniforms_for(draw, range(start, start + len(chunk)), horizon, kw["team_size"])
        env = AdvisedEnv(len(chunk), horizon=horizon, **kw)

        def act(t):
            local, mask = env.local()
            return policy.act(local, mask, uniforms=draws[t])
    frames = []
    with env:
        env.reset(chunk)
        for t in range(horizon):
            actions = act(t)
            state = env.state()
            if int(state["t"][lane]) != t:
                raise RuntimeError(f"{ep['id']}: lane clock {int(state['t'][lane])} at step {t}")
            reward, done = env.step(actions)
            after = env.metrics()
            frames.append({"t": t + 1, "pos": state["pos"][lane].tolist(), "heading": state["heading"][lane].tolist(),
                           "actions": actions[lane].tolist(), "coverage": float(after["coverage"][lane]),
                           "relay_cells": int(after["relay_cells"][lane]), "sends": int(after["sends"][lane]),
                           "team_reward": float(reward[lane, 0, 0])})
            if done[lane]:
                break
        end, final = env.state(), env.metrics()
    return {"pool": Path(pool).name, "map": m, "terrain": maps[m].tolist(), "horizon": horizon, "draw_seed": draw,
            "checkpoint": ckpt.as_posix() if ckpt else None, "peer": kw["peer"], "auto_send": kw["auto_send"],
            "radio_range": 0, "end_pos": end["pos"][lane].tolist(), "end_heading": end["heading"][lane].tolist(),
            "final_metrics": {k: float(v[lane]) for k, v in final.items()}, "frames": frames}


def main():
    import torch
    torch.set_num_threads(1)  # as addendum2_study.evaluate_job
    os.chdir(ft.ROOT)
    ps.verify()
    sel = select()
    p, d = ps.plan(), ps.derived()
    (OUT / "plain").mkdir(parents=True, exist_ok=True)
    entries = []
    for ep in sel["episodes"]:
        plain = run_episode(ep)
        (OUT / "plain" / f"{ep['id']}.json").write_text(json.dumps(plain, separators=(",", ":")) + "\n")
        row = test_row(ep)
        differ = [k for k in ps.METRICS if plain["final_metrics"][k] != row[k]]
        if differ:
            raise ValueError(f"{ep['id']}: differs from the test row on {', '.join(differ)}")
        verify(plain)
        events, metrics = ft.replay(plain)
        grid = ps.setting_maps(SETTING)[1][ep["map"]]
        kw = ps.env_args(SETTING, ep["arm"])
        trace = {"schema": ft.SCHEMA, "id": ep["id"], "controller": ep["controller"], "label": ep["label"],
                 "seed": ep["seed"], "setting": SETTING, "suite": p["settings"][SETTING]["suite"], "map_index": ep["map"],
                 "map_sha256": hashlib.sha256(np.ascontiguousarray(grid).tobytes()).hexdigest(), "side": len(grid),
                 "horizon": plain["horizon"], "team": len(plain["frames"][0]["actions"]), "peer": plain["peer"],
                 "auto_send": plain["auto_send"], "blackout": kw["blackout"], "terrain": plain["terrain"],
                 "lander": events["lander"], "targets": events["targets"], "start": events["start"],
                 "initial_seen": events["initial_seen"], "directions": [list(v) for v in DIRECTIONS],
                 "end": events["end"], "metrics": metrics, "test_row": row, "test_row_match": True,
                 "frames": events["frames"]}
        (ft.TRACES / f"{ep['id']}.json").write_text(json.dumps(trace, separators=(",", ":"), ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
        entries.append({"id": ep["id"], "file": f"{ep['id']}.json", "controller": ep["controller"], "label": ep["label"],
                        "seed": ep["seed"], "setting": SETTING, "map_index": ep["map"], "side": len(grid),
                        "team": trace["team"],
                        "metrics": {k: metrics[k] for k in ("coverage_auc", "coverage", "complete", "steps",
                                                            "relay_cells", "sends", "useful_send_fraction")},
                        "test_row_match": True})
        print(f"{ep['id']}: {len(plain['frames'])} steps, coverage {metrics['coverage']:.4f}, complete "
              f"{metrics['complete']}; matches the test row; replay_check passed", flush=True)
    index_path = ft.TRACES / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["traces"] = [t for t in index["traces"] if t.get("setting") != SETTING] + entries
    index["long_missions"] = {"path": ps.OUT.as_posix(), "commit": d["commit"], "draw_seed": d["draw_seed"],
                              "horizon": int(p["settings"][SETTING]["horizon"]),
                              "protocol_sha256": ps.sha_norm(ps.OUT / "protocol.json"),
                              "map_rule": MAP_RULE, "seed_rule": SEED_RULE, "map": sel["map"], "seeds": sel["seeds"],
                              "exported_by": "lunar.film_traces_long"}
    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"index.json: {len(index['traces'])} traces ({len(entries)} long)")


if __name__ == "__main__":
    main()
