"""Train and evaluate MAPPO with decentralized frontier action proposals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .env import BatchEnv, CRITIC_DIM, METRICS, OBS_DIM
from .evaluate import uniforms_for, write_csv
from .learn import Config, Policy, Rollouts, append_csv, network, optimize, provenance, save_atomic
from .maps import load_pool

ROOT = Path("results/extension/hybrid")
SEEDS = (11, 22, 33, 44, 55)
# These are the two validation-selected, fixed-planner thresholds in the original study.
SCALES = {"base": ("train", "val", 128, 12), "large": ("train64", "val64", 512, 32)}
PRIOR = 1.5
DIM = OBS_DIM + 12
EYE = np.eye(4, dtype=np.float32)


def constraint(local, physical_mask, proposals):
    """Deduplicate proposals into motor-action support; broadcasts obey the physical radio mask."""
    votes = EYE[proposals]
    mask = votes.any(axis=-2)
    mask[..., 3] |= physical_mask[..., 3]
    mask &= physical_mask
    if not mask.any(axis=-1).all():
        raise RuntimeError("Frontier advice supplied no valid action")
    features = np.concatenate((local, votes.reshape(*local.shape[:-1], 12)), axis=-1)
    return features, mask


class GuidedEnv(BatchEnv):
    def __init__(self, batch_size, *, q, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.q = q

    def proposals(self):
        return np.stack([self.heuristic(q) for q in (4, self.q, 128)], axis=-1)

    def observe(self):
        local, privileged, physical = super().observe()
        local, mask = constraint(local, physical, self.proposals())
        return local, privileged, mask

    def local(self):
        local, physical = super().local()
        return constraint(local, physical, self.proposals())


class GuidedActor(nn.Module):
    """An MLP residual on the nominal planner's fixed logit preference."""
    def __init__(self, hidden=64):
        super().__init__()
        self.residual = network(DIM, hidden, 4, .01)

    def forward(self, x):
        return self.residual(x) + PRIOR * x[..., OBS_DIM+4:OBS_DIM+8]


def evaluate(maps, *, horizon, q, controller, policy=None, seed=993017, batch=50):
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start+batch]
        ids = range(start, start+len(chunk))
        draws = uniforms_for(seed, ids, horizon, 3)
        with GuidedEnv(len(chunk), q=q, horizon=horizon) as env:
            env.reset(chunk)
            active = np.ones((len(chunk), 1), dtype=bool)
            decisions = np.zeros(len(chunk), dtype=int)
            overrides = np.zeros_like(decisions)
            choices = np.zeros_like(decisions)
            for u in draws:
                local, mask = env.local()
                nominal = local[..., OBS_DIM+4:OBS_DIM+8]
                if controller == "learned":
                    actions = policy.act(local, mask, uniforms=u)
                elif controller in ("uniform", "prior"):
                    weights = mask.astype(np.float64)
                    if controller == "prior":
                        weights *= np.exp(nominal.astype(np.float64) * PRIOR)
                    cdf = (weights / weights.sum(axis=-1, keepdims=True)).cumsum(axis=-1)
                    cdf[..., -1] = 1.
                    actions = (u[..., None] >= cdf).sum(axis=-1).astype(np.int32)
                else:
                    raise ValueError(controller)
                decisions += active[:, 0] * env.team_size
                choices += ((mask.sum(axis=-1) > 1) & active).sum(axis=-1)
                overrides += ((actions != nominal.argmax(axis=-1)) & active).sum(axis=-1)
                _, done = env.step(actions)
                active = ~done[:, None]
                if done.all():
                    break
            final = env.metrics()
            for lane, map_id in enumerate(ids):
                rows.append({"map": map_id, "map_hash": hashlib.sha256(chunk[lane]).hexdigest(),
                             **{key: float(value[lane]) for key, value in final.items()},
                             "rover_decisions": int(decisions[lane]), "multiple_choices": int(choices[lane]),
                             "nominal_overrides": int(overrides[lane])})
    return rows


def validation(policy, maps, cfg, q):
    rows = evaluate(maps, horizon=cfg.horizon, q=q, controller="learned", policy=policy,
                    seed=cfg.val_seed, batch=cfg.val_batch)
    return {("episode_steps" if key == "steps" else key): float(np.mean([r[key] for r in rows]))
            for key in METRICS}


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


def load(path):
    model = torch.load(path, map_location="cpu", weights_only=True)
    actor = GuidedActor(model["hidden"])
    actor.load_state_dict(model["actor"])
    return Policy(actor.eval()), model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--steps", type=int, default=1048576)
    tr.add_argument("--output", type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--pool", type=Path, required=True)
    ev.add_argument("--draw-seed", type=int, default=993017)
    ev.add_argument("--controller", choices=["learned", "uniform", "prior"], default="learned")
    ev.add_argument("--checkpoint", type=Path)
    ev.add_argument("--output", type=Path, required=True)
    for child in (tr, ev):
        child.add_argument("--scale", choices=SCALES, required=True)
        child.add_argument("--seed", type=int, default=11)
    a = p.parse_args()
    if a.action == "train":
        return train(a.scale, a.seed, a.output, a.steps)
    torch.set_num_threads(1)
    _, _, horizon, q = SCALES[a.scale]
    policy = None
    if a.controller == "learned":
        policy, model = load(a.checkpoint or ROOT / "runs" / a.scale / str(a.seed) / "best.pt")
        if model["q"] != q or model["scale"] != a.scale:
            p.error("Checkpoint scale does not match --scale")
    rows = evaluate(load_pool(a.pool), horizon=horizon, q=q, controller=a.controller,
                    policy=policy, seed=a.draw_seed)
    write_csv(a.output, rows)
    print(a.controller, a.scale, "area", np.mean([r["coverage_auc"] for r in rows]),
          "completion", np.mean([r["complete"] for r in rows]), flush=True)


if __name__ == "__main__":
    main()
