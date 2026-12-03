"""lunar.hybrid's guided MAPPO trainer with a selectable reward variant (used by lunar.fair).

A copy of lunar.hybrid.config and lunar.hybrid.train whose only change is the variant argument, so that
lunar/hybrid.py, whose hash seals archived studies, stays byte-identical.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from .env import CRITIC_DIM
from .hybrid import DIM, ROOT, SCALES, GuidedActor, GuidedEnv, validation
from .learn import Config, Policy, Rollouts, append_csv, network, optimize, provenance, save_atomic
from .maps import load_pool


def config(scale, seed, output, steps=1048576, variant="shared"):
    train_name, val_name, horizon, _ = SCALES[scale]
    return Config(train_pool=f"data/{train_name}.npz", val_pool=f"data/{val_name}.npz",
                  output=str(output), variant=variant, seed=seed, horizon=horizon, steps=steps,
                  batch=64, rollout=32, eval_every=min(131072, steps), minibatch=1024)


def train(scale, seed, output=None, steps=1048576, variant="shared"):
    out = Path(output) if output else ROOT / "runs" / scale / str(seed)
    cfg = config(scale, seed, out, steps, variant)
    cfg.check()
    q = SCALES[scale][3]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}. Select a fresh --output directory.")
    pool, val = load_pool(cfg.train_pool), load_pool(cfg.val_pool)
    if not {m.tobytes() for m in pool}.isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    metadata = {**provenance(cfg), "planner_qs": [4, q, 128], "nominal_logit_prior": PRIOR,
                "selection": "maximum mean validation coverage_auc; earlier trained checkpoint wins ties"}
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    with GuidedEnv(cfg.batch, q=q, **cfg.env_args()) as env:
        collector = Rollouts(env, pool, cfg)
        actor = GuidedActor(cfg.hidden)
        policy = Policy(actor)
        critic = network(DIM + CRITIC_DIM, cfg.hidden, 1, 1.0)
        optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg.lr, eps=1e-5)
        append_csv(out / "validation.csv", {"steps": 0, **validation(policy, val, cfg, q)})
        start = time.perf_counter()
        tick = 0
        best = -np.inf
        while tick < steps:
            length = min(cfg.rollout, (steps-tick) // cfg.batch)
            data, reward = collector.collect(actor, critic, length)
            stats = optimize(actor, critic, optimizer, data, cfg)
            old_tick = tick
            tick += length * cfg.batch
            append_csv(out / "training.csv", {"steps": tick, "episodes": int(collector.episode.sum()),
                                               "shared_reward": reward[0], **stats})
            if tick // cfg.eval_every == old_tick // cfg.eval_every and tick < steps:
                continue
            metrics = validation(policy, val, cfg, q)
            append_csv(out / "validation.csv", {"steps": tick, **metrics})
            score = metrics["coverage_auc"]
            if not np.isfinite(score):
                raise FloatingPointError("Non-finite validation area")
            model = dict(actor=actor.state_dict(), hidden=cfg.hidden, steps=tick, scale=scale,
                         seed=seed, validation_auc=score, q=q, variant=cfg.variant)
            if score > best:
                best = score
                save_atomic(model, out / "best.pt")
            print(f"{scale} {seed} step {tick}  area {score:.5f}  "
                  f"completion {metrics['complete']:.3f}", flush=True)
        save_atomic({**model, "critic": critic.state_dict()}, out / "last.pt")
    (out / "complete.json").write_text(json.dumps({"seed": seed, "joint_steps": tick,
                                                   "training_seconds": time.perf_counter()-start,
                                                   "validation_best": float(best)}, indent=2) + "\n")
