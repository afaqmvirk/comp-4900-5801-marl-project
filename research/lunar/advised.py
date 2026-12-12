"""MAPPO with planner advice as observation, not as an action restriction.

The actor sees the rover's 96 own-map features plus one-hot votes from three frontier planners
(Q=4, Q=32, Q=128), which is exactly the information the hand rules use. Unlike lunar.hybrid, every
physically valid action stays available. The actor's logits are an MLP residual plus learnable
per-planner vote weights, initialised so the untrained policy prefers the Q=32 suggestion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .env import BatchEnv, CRITIC_DIM, METRICS, OBS_DIM
from .evaluate import uniforms_for
from .learn import Config, Policy, Rollouts, append_csv, network, optimize, provenance, save_atomic
from .maps import load_pool

Q = 32
DIM = OBS_DIM + 12
EYE = np.eye(4, dtype=np.float32)


class AdvisedEnv(BatchEnv):
    def __init__(self, batch_size, *, q=Q, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.q = q

    def votes(self):
        proposals = np.stack([self.heuristic(q) for q in (4, self.q, 128)], axis=-1)
        return EYE[proposals].reshape(*proposals.shape[:-1], 12)

    def observe(self):
        local, privileged, mask = super().observe()
        return np.concatenate((local, self.votes()), axis=-1), privileged, mask

    def local(self):
        local, mask = super().local()
        return np.concatenate((local, self.votes()), axis=-1), mask


class AdvisedActor(nn.Module):
    def __init__(self, hidden=64, prior=(0., 2., 0.), depth=2):
        super().__init__()
        self.depth = depth
        if depth == 2:
            self.residual = network(DIM, hidden, 4, .01)
        else:
            layers, width = [], DIM
            for _ in range(depth):
                layers += [nn.Linear(width, hidden), nn.Tanh()]
                width = hidden
            head = nn.Linear(width, 4)
            nn.init.orthogonal_(head.weight, .01)
            nn.init.zeros_(head.bias)
            for layer in layers:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, np.sqrt(2))
                    nn.init.zeros_(layer.bias)
            self.residual = nn.Sequential(*layers, head)
        self.prior = nn.Parameter(torch.tensor(prior, dtype=torch.float32))

    def forward(self, x):
        votes = x[..., OBS_DIM:].reshape(*x.shape[:-1], 3, 4)
        return self.residual(x) + (self.prior[:, None] * votes).sum(-2)


def evaluate(maps, policy=None, *, horizon=512, seed=993017, batch=64, controller="learned"):
    """controller: learned, or prior (the untrained vote preference alone, sampled)."""
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start+batch]
        ids = range(start, start + len(chunk))
        with AdvisedEnv(len(chunk), horizon=horizon) as env:
            env.reset(chunk)
            for u in uniforms_for(seed, ids, horizon, 3):
                local, mask = env.local()
                if controller == "learned":
                    actions = policy.act(local, mask, uniforms=u)
                else:
                    votes = local[..., OBS_DIM+4:OBS_DIM+8].astype(np.float64)
                    weights = mask * np.exp(2. * votes)
                    cdf = (weights / weights.sum(-1, keepdims=True)).cumsum(-1)
                    cdf[..., -1] = 1.
                    actions = (u[..., None] >= cdf).sum(-1).astype(np.int32)
                _, done = env.step(actions)
                if done.all():
                    break
            final = env.metrics()
        for lane, map_id in enumerate(ids):
            rows.append({"map": map_id, "map_hash": hashlib.sha256(chunk[lane]).hexdigest(),
                         **{k: float(v[lane]) for k, v in final.items()}})
    return rows


def train(output, *, variant="shared", seed=11, steps=4194304, hidden=64, depth=2, horizon=512,
          batch=64, lr=5e-4, entropy=.01, train_pool="data/train64.npz", val_pool="data/val64.npz",
          eval_every=262144, prior=2.):
    out = Path(output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(train_pool=train_pool, val_pool=val_pool, output=str(out), variant=variant, seed=seed,
                 steps=steps, batch=batch, rollout=32, horizon=horizon, hidden=hidden, lr=lr,
                 entropy=entropy, minibatch=1024, eval_every=eval_every)
    cfg.check()
    pool, val = load_pool(train_pool), load_pool(val_pool)
    if not {m.tobytes() for m in pool}.isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    meta = {**provenance(cfg), "actor": "AdvisedActor", "depth": depth, "prior_init": [0., prior, 0.],
            "planner_qs": [4, Q, 128], "action_space": "all physically valid actions",
            "selection": "maximum mean validation coverage_auc; earlier checkpoint wins ties"}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    with AdvisedEnv(batch, horizon=horizon) as env:
        collector = Rollouts(env, pool, cfg)
        actor = AdvisedActor(hidden, (0., prior, 0.), depth)
        policy = Policy(actor)
        critic = network(DIM + CRITIC_DIM, hidden, 1, 1.0)
        optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr, eps=1e-5)

        def validate():
            rows = evaluate(val, policy, horizon=horizon, seed=cfg.val_seed)
            return {("episode_steps" if k == "steps" else k): float(np.mean([r[k] for r in rows]))
                    for k in METRICS}

        append_csv(out / "validation.csv", {"steps": 0, **validate()})
        start, tick, best = time.perf_counter(), 0, -np.inf
        while tick < steps:
            length = min(cfg.rollout, (steps - tick) // batch)
            data, reward = collector.collect(actor, critic, length)
            stats = optimize(actor, critic, optimizer, data, cfg)
            old, tick = tick, tick + length * batch
            append_csv(out / "training.csv", {"steps": tick, "episodes": int(collector.episode.sum()),
                                               "team": reward[0], "prior": actor.prior.detach().tolist(),
                                               **stats})
            if tick // eval_every == old // eval_every and tick < steps:
                continue
            metrics = validate()
            append_csv(out / "validation.csv", {"steps": tick, **metrics})
            score = metrics["coverage_auc"]
            model = dict(actor=actor.state_dict(), hidden=hidden, depth=depth, steps=tick, seed=seed,
                         variant=variant, horizon=horizon, validation_auc=score)
            if score > best:
                best = score
                save_atomic(model, out / "best.pt")
            print(f"advised {variant} {seed} step {tick} area {score:.4f} best {best:.4f}", flush=True)
        save_atomic({**model, "critic": critic.state_dict()}, out / "last.pt")
    (out / "complete.json").write_text(json.dumps({"seed": seed, "joint_steps": tick,
                                                   "training_seconds": time.perf_counter() - start,
                                                   "validation_best": float(best)}, indent=2) + "\n")


def load(path):
    model = torch.load(path, map_location="cpu", weights_only=True)
    actor = AdvisedActor(model["hidden"], depth=model.get("depth", 2))
    actor.load_state_dict(model["actor"])
    return Policy(actor.eval()), model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--variant", default="shared")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=4194304)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--entropy", type=float, default=.01)
    p.add_argument("--prior", type=float, default=2.)
    p.add_argument("--eval-every", type=int, default=262144)
    a = p.parse_args()
    train(a.output, variant=a.variant, seed=a.seed, steps=a.steps, hidden=a.hidden, depth=a.depth,
          horizon=a.horizon, batch=a.batch, lr=a.lr, entropy=a.entropy, eval_every=a.eval_every,
          prior=a.prior)


if __name__ == "__main__":
    main()
