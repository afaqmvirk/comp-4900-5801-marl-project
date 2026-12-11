"""Evaluate saved policies on identical maps with paired per-map action randomness."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .env import BatchEnv
from .maps import load_pool


def uniforms_for(suite_seed, map_ids, horizon, n):
    streams = [np.random.default_rng(np.random.SeedSequence([suite_seed, int(i)]))
               .random((horizon, n)) for i in map_ids]
    return np.stack(streams, axis=1)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def evaluate(pool_path, checkpoint=None, controller="learned", *, n=3, horizon=128,
             peer=True, auto_send=False, blackout=False, radio_range=0, q=12,
             seed=81041, batch=50, only=None, trace_path=None, audit=False):
    pool = load_pool(pool_path)
    ids = np.arange(len(pool)) if only is None else np.asarray(only, dtype=int)
    if not len(ids) or np.any(ids < 0) or np.any(ids >= len(pool)):
        raise ValueError("invalid map IDs")
    policy = None
    if controller == "learned":
        from .learn import load_policy
        import torch
        torch.set_num_threads(1)
        policy = load_policy(checkpoint)
    elif controller not in {"random", "frontier"}:
        raise ValueError(controller)
    if trace_path and len(ids) != 1:
        raise ValueError("one replay file records one episode")
    results = []
    for start in range(0, len(ids), batch):
        group = ids[start:start+batch]
        with BatchEnv(len(group), team_size=n, horizon=horizon, peer=peer,
                      auto_send=auto_send, blackout=blackout, radio_range=radio_range) as env:
            env.reset(pool[group])
            if policy is not None and getattr(policy, "recurrent", False):
                policy.reset()
            uniforms = uniforms_for(seed, group, horizon, n)
            series = []
            frames = []
            for t in range(horizon):
                if controller == "frontier":
                    actions = env.heuristic(q=q)
                else:
                    local, mask = env.local()
                    if policy is not None:
                        if getattr(policy, "recurrent", False):
                            local = env.reactive()
                        actions = policy.act(local, mask, uniforms=uniforms[t])
                    else:
                        probs = mask / mask.sum(axis=-1, keepdims=True)
                        actions = np.minimum((uniforms[t,...,None] >= probs.cumsum(-1)).sum(-1), 3)
                if trace_path:
                    state = env.state()
                    before = {"pos": state["pos"][0].tolist(), "heading": state["heading"][0].tolist()}
                reward, done = env.step(actions)
                if audit or trace_path:
                    metrics = env.metrics()
                    series.append(metrics["coverage"].copy())
                if trace_path:
                    frames.append(dict(t=t+1, **before, actions=actions[0].tolist(),
                                       coverage=float(metrics["coverage"][0]),
                                       relay_cells=int(metrics["relay_cells"][0]),
                                       sends=int(metrics["sends"][0]),
                                       team_reward=float(reward[0, 0, 0])))
                if np.all(done):
                    break
            final = env.metrics()
            if series:
                # A completed episode holds at full coverage until the common time limit.
                series.extend([series[-1]] * (horizon - len(series)))
                np.testing.assert_allclose(np.mean(series, axis=0), final["coverage_auc"],
                                           rtol=1e-5, atol=1e-6)
            for i, mid in enumerate(group):
                results.append({"map": int(mid), "map_hash": hashlib.sha256(pool[mid]).hexdigest(),
                                **{name: float(col[i]) for name, col in final.items()}})
            if trace_path:
                end = env.state()
                path = Path(trace_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"pool": Path(pool_path).name, "map": int(group[0]),
                                            "terrain": pool[group[0]].tolist(), "horizon": horizon,
                                            "draw_seed": seed, "checkpoint": str(checkpoint),
                                            "peer": peer, "auto_send": auto_send, "radio_range": radio_range,
                                            "end_pos": end["pos"][0].tolist(),
                                            "end_heading": end["heading"][0].tolist(),
                                            "final_metrics": {k: float(v[0]) for k, v in final.items()},
                                            "frames": frames},
                                           separators=(",", ":")) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--controller", choices=["learned","frontier","random"], default="learned")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--q", type=int, default=12)
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--seed", type=int, default=81041)
    parser.add_argument("--peer-off", action="store_true")
    parser.add_argument("--auto-send", action="store_true")
    parser.add_argument("--blackout", action="store_true")
    parser.add_argument("--radio-range", type=int, default=0)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--map", type=int)
    parser.add_argument("--trace", type=Path)
    p = parser.parse_args()
    rows = evaluate(p.pool, p.checkpoint, p.controller, n=p.n, horizon=p.horizon,
                    peer=not p.peer_off, auto_send=p.auto_send, blackout=p.blackout,
                    radio_range=p.radio_range, q=p.q, seed=p.seed, batch=p.batch,
                    only=[p.map] if p.map is not None else None, trace_path=p.trace, audit=p.audit)
    write_csv(p.output, rows)
    print(json.dumps({k: np.mean([row[k] for row in rows]) for k in rows[0]
                      if k not in ("map","map_hash")}))


if __name__ == "__main__":
    main()
