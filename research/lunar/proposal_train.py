"""MAPPO trainer for the proposal-completion study (see PROPOSAL_STUDY_PROTOCOL.md).

Reuses lunar.advised2's repaired recipe (separate actor/critic optimizers and clipping, value normalization,
learning-rate and entropy schedules, desynchronized lanes) and lunar.advised's actor: the rover's 96 own-map
features plus the Q4/Q32/Q128 frontier-planner suggestions, every physically valid action, no hand-rule input.
Adds what the proposal's arms need without touching any file sealed by the earlier confirmation:
- reward variants shared, flat, difference, shaping, full, and ippo (full reward, no centralized critic);
- communication modes: broadcast, lander_only (rovers can send only to the lander), auto (free automatic
  broadcast every step, send action masked);
- any training/validation pool, horizon and team size.
The default discount 0.99 equals the simulator's fixed shaping discount, so potential-based shaping is exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .advised import DIM, AdvisedActor, AdvisedEnv
from .advised2 import Collector, ValueNorm, optimize
from .env import METRICS
from .evaluate import uniforms_for
from .learn import Config, Policy, append_csv, critic_input, network, provenance, save_atomic
from .maps import load_pool

COMM = {"broadcast": dict(peer=True, auto_send=False), "lander_only": dict(peer=False, auto_send=False),
        "auto": dict(peer=True, auto_send=True)}


def env_kwargs(comm="broadcast", team_size=3, blackout=False):
    return {**COMM[comm], "team_size": team_size, "blackout": blackout}


def evaluate(maps, policy, *, horizon=512, seed=993017, batch=64, kwargs=None):
    """One row per map. kwargs go to AdvisedEnv (team_size, peer, auto_send, blackout)."""
    kwargs = kwargs or env_kwargs()
    team = kwargs.get("team_size", 3)
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start + batch]
        ids = range(start, start + len(chunk))
        with AdvisedEnv(len(chunk), horizon=horizon, **kwargs) as env:
            env.reset(chunk)
            for u in uniforms_for(seed, ids, horizon, team):
                local, mask = env.local()
                _, done = env.step(policy.act(local, mask, uniforms=u))
                if done.all():
                    break
            final = env.metrics()
        for lane, map_id in enumerate(ids):
            rows.append({"map": map_id, "map_hash": hashlib.sha256(chunk[lane]).hexdigest(),
                         **{k: float(v[lane]) for k, v in final.items()}})
    return rows


def train(output, *, variant="full", comm="broadcast", seed=11, steps=8388608, hidden=64, critic_hidden=128,
          horizon=512, batch=64, rollout=32, minibatch=1024, epochs=4, lr=5e-4, entropy=(.01, .001), gamma=0.99,
          lam=0.95, train_pool="data/train64.npz", val_pool="data/val64.npz", eval_every=524288, prior=2.0):
    out = Path(output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(train_pool=train_pool, val_pool=val_pool, output=str(out), variant=variant, seed=seed, steps=steps,
                 batch=batch, rollout=rollout, horizon=horizon, hidden=hidden, lr=lr, entropy=entropy[0],
                 minibatch=minibatch, eval_every=eval_every, epochs=epochs, lam=lam,
                 peer_off=(comm == "lander_only"), auto_send=(comm == "auto"))
    cfg.check()
    pool, val = load_pool(train_pool), load_pool(val_pool)
    if not {m.tobytes() for m in pool}.isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    kwargs = env_kwargs(comm)
    meta = {**provenance(cfg), "trainer": "lunar.proposal_train", "actor": "AdvisedActor", "critic_hidden": critic_hidden,
            "comm": comm, "advice": "planner", "prior_init": [0., prior, 0.], "gamma": gamma, "lam": lam,
            "lr_schedule": "linear to 0", "entropy_schedule": list(entropy), "actor_clip": 0.5, "critic_clip": 10.0,
            "value_norm": True, "desync": True, "action_space": "all physically valid actions",
            "selection": "best.pt = maximum mean validation coverage_auc; last.pt = final weights"}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    norm = ValueNorm()
    with AdvisedEnv(batch, horizon=horizon, **kwargs) as env:
        collector = Collector(env, pool, cfg, norm, gamma)
        actor = AdvisedActor(hidden, (0., prior, 0.))
        local, privileged, _ = env.observe()
        critic_dim = critic_input(local, privileged, variant).shape[-1]
        critic = network(critic_dim, critic_hidden, 1, 1.0)
        opt_actor = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
        opt_critic = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)
        policy = Policy(actor)
        warmup = collector.desync(actor)

        def validate():
            rows = evaluate(val, policy, horizon=horizon, seed=cfg.val_seed, kwargs=kwargs)
            return {("episode_steps" if k == "steps" else k): float(np.mean([r[k] for r in rows])) for k in METRICS}

        append_csv(out / "validation.csv", {"steps": 0, **validate()})
        start, tick, best = time.perf_counter(), 0, -np.inf
        while tick < steps:
            frac = tick / steps
            for opt in (opt_actor, opt_critic):
                for group in opt.param_groups:
                    group["lr"] = lr * (1 - frac)
            ent = entropy[0] + (entropy[1] - entropy[0]) * frac
            length = min(rollout, (steps - tick) // batch)
            data, reward = collector.collect(actor, critic, length)
            stats = optimize(actor, critic, opt_actor, opt_critic, data, cfg, ent, epochs, 0.0)
            old, tick = tick, tick + length * batch
            append_csv(out / "training.csv", {"steps": tick, "team": reward[0], "difference": reward[1],
                                               "shaping": reward[2], "flat": reward[3], "lr": lr * (1 - frac),
                                               "entropy_coef": ent, **stats})
            if tick // eval_every == old // eval_every and tick < steps:
                continue
            metrics = validate()
            append_csv(out / "validation.csv", {"steps": tick, **metrics})
            score = metrics["coverage_auc"]
            model = dict(actor=actor.state_dict(), hidden=hidden, depth=2, steps=tick, seed=seed, variant=variant,
                         comm=comm, horizon=horizon, validation_auc=score, trainer="proposal_train")
            if score > best:
                best = score
                save_atomic(model, out / "best.pt")
            print(f"proposal {variant}/{comm} {seed} step {tick} area {score:.4f} best {best:.4f}", flush=True)
        save_atomic({**model, "critic": critic.state_dict(), "value_norm": norm.state()}, out / "last.pt")
    (out / "complete.json").write_text(json.dumps({"seed": seed, "joint_steps": tick, "warmup_steps": warmup,
                                                   "training_seconds": time.perf_counter() - start,
                                                   "validation_best": float(best)}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--variant", default="full", choices=["shared", "flat", "difference", "shaping", "full", "ippo"])
    p.add_argument("--comm", default="broadcast", choices=list(COMM))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=8388608)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--train-pool", default="data/train64.npz")
    p.add_argument("--val-pool", default="data/val64.npz")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--eval-every", type=int, default=524288)
    a = p.parse_args()
    train(a.output, variant=a.variant, comm=a.comm, seed=a.seed, steps=a.steps, horizon=a.horizon,
          train_pool=a.train_pool, val_pool=a.val_pool, gamma=a.gamma, lam=a.lam, eval_every=a.eval_every)


if __name__ == "__main__":
    main()
