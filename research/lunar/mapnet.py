"""MAPPO with a convolutional view of each rover's own map (the proposal's actor design).

Observation per rover (all from the rover's own knowledge):
- the 96 own-map features and one-hot suggestions of the Q=4/32/128 frontier planners and of the tuned
  teammate-aware hand rule (112 values, the same information the hand rules use);
- a 17x17 heading-up crop of its accumulated map with 7 flag channels (unknown, blocked, POI, unsent,
  received-only, last-known teammate, lander);
- a 16x16 north-up summary of its whole map with 8 count planes (known, hazard, POI, unsent,
  received-only, self, lander, last-known teammates).
Every physically valid action is available. Training uses lunar.advised2's repaired MAPPO recipe; the
46 privileged features are used only by the critic during training.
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
import torch.nn.functional as F

from .advised2 import Collector, ValueNorm
from .env import CRITIC_DIM, METRICS, OBS_DIM
from .env_maps import MapBatchEnv
from .evaluate import uniforms_for
from .hand_coord import params as coord_params
from .learn import Config, append_csv, critic_input, gae, mix_rewards, provenance, save_atomic
from .maps import load_pool

FEATS = OBS_DIM + 16
CROP, POOL, GRID = 17, 4, 16
EGO = CROP * CROP
COARSE = 8 * GRID * GRID
DIM = FEATS + EGO + COARSE
EYE = np.eye(4, dtype=np.float32)
BITS = torch.tensor([1, 2, 4, 8, 16, 32, 64]).view(1, 7, 1, 1)


class MapAdvisedEnv(MapBatchEnv):
    """coord=None leaves the hand-rule suggestion channel at zero (the proposal-faithful CNN arm)."""
    def __init__(self, batch_size, *, coord, q=32, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.q, self._tick, self._cache = q, 0, None
        self.coord_values = None if coord is None else coord_params(coord)

    def extras(self):
        if self._cache is None or self._cache[0] != self._tick:
            planner = np.stack([self.heuristic(q) for q in (4, self.q, 128)], axis=-1)
            votes = EYE[planner].reshape(*planner.shape[:-1], 12)
            if self.coord_values is None:
                rule = np.zeros((*planner.shape[:-1], 4), dtype=np.float32)
            else:
                rule = EYE[self.coord(self.coord_values)]
            # The whole-map summary is always 16x16: blocks of side/16 cells, counts rescaled to 4x4-block units.
            pool = self._side // GRID
            ego, coarse = self.map_planes(CROP, pool)
            coarse = coarse.astype(np.float32)
            coarse[..., :5, :, :] *= 16.0 / (pool * pool)
            lead = votes.shape[:-1]
            self._cache = (self._tick, np.concatenate((votes, rule, ego.reshape(*lead, EGO).astype(np.float32),
                                                       coarse.reshape(*lead, COARSE)), axis=-1))
        return self._cache[1]

    def reset(self, maps):
        self._tick, self._cache = self._tick + 1, None
        super().reset(maps)

    def reset_at(self, indices, maps):
        self._tick, self._cache = self._tick + 1, None
        super().reset_at(indices, maps)

    def step(self, actions):
        self._tick, self._cache = self._tick + 1, None
        return super().step(actions)

    def observe(self):
        local, privileged, mask = super().observe()
        return np.concatenate((local, self.extras()), axis=-1), privileged, mask

    def local(self):
        local, mask = super().local()
        return np.concatenate((local, self.extras()), axis=-1), mask


def init_linear(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class MapActor(nn.Module):
    def __init__(self, width=128, prior=(0., 2., 0., 0.)):
        super().__init__()
        r2 = float(np.sqrt(2))
        self.ego = nn.Sequential(
            init_linear(nn.Conv2d(7, 16, 3, 1, 1), r2), nn.ReLU(),
            init_linear(nn.Conv2d(16, 32, 3, 2, 1), r2), nn.ReLU(),
            init_linear(nn.Conv2d(32, 32, 3, 2, 1), r2), nn.ReLU(), nn.Flatten(),
            init_linear(nn.Linear(32 * 5 * 5, width), r2), nn.ReLU())
        self.coarse = nn.Sequential(
            init_linear(nn.Conv2d(8, 16, 3, 1, 1), r2), nn.ReLU(),
            init_linear(nn.Conv2d(16, 32, 3, 2, 1), r2), nn.ReLU(),
            init_linear(nn.Conv2d(32, 32, 3, 2, 1), r2), nn.ReLU(), nn.Flatten(),
            init_linear(nn.Linear(32 * 4 * 4, width), r2), nn.ReLU())
        self.head = nn.Sequential(init_linear(nn.Linear(2 * width + FEATS, width), r2), nn.Tanh(),
                                  init_linear(nn.Linear(width, 4), .01))
        self.prior = nn.Parameter(torch.tensor(prior, dtype=torch.float32))

    def forward(self, x):
        lead = x.shape[:-1]
        x = x.reshape(-1, DIM)
        feats = x[:, :FEATS]
        ego = ((x[:, FEATS:FEATS + EGO].long().view(-1, 1, CROP, CROP) & BITS.to(x.device)) > 0).float()
        coarse = x[:, FEATS + EGO:].view(-1, 8, GRID, GRID) / 16.0
        logits = self.head(torch.cat((self.ego(ego), self.coarse(coarse), feats), dim=-1))
        votes = feats[:, OBS_DIM:].view(-1, 4, 4)
        logits = logits + (self.prior.view(1, 4, 1) * votes).sum(1)
        return logits.view(*lead, 4)


class SliceCritic(nn.Module):
    """Value MLP on the 112 advice features and the 46 privileged features only."""
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(init_linear(nn.Linear(FEATS + CRITIC_DIM, hidden), float(np.sqrt(2))), nn.Tanh(),
                                 init_linear(nn.Linear(hidden, hidden), float(np.sqrt(2))), nn.Tanh(),
                                 init_linear(nn.Linear(hidden, 1), 1.0))

    def forward(self, x):
        return self.net(torch.cat((x[..., :FEATS], x[..., -CRITIC_DIM:]), dim=-1))


def masked(actor, local, mask):
    return actor(local).masked_fill(~mask, -1e9)


class MapCollector(Collector):
    def __init__(self, env, pool, cfg, norm, device, gamma=0.99):
        super().__init__(env, pool, cfg, norm, gamma)
        self.device = device

    @torch.inference_mode()
    def desync(self, actor):
        horizon, batch = self.cfg.horizon, self.cfg.batch
        offsets = (np.arange(batch) * horizon) // batch
        for t in range(horizon):
            local, _, mask = self.env.observe()
            probs = masked(actor, torch.from_numpy(local).to(self.device), torch.from_numpy(mask).to(self.device)).softmax(-1)
            actions = torch.multinomial(probs.reshape(-1, 4), 1).reshape(batch, self.cfg.team_size).cpu().numpy()
            _, done = self.env.step(actions.astype(np.int32))
            self.age += 1
            self._reset_lanes(np.flatnonzero((horizon - offsets == t + 1) | done))
        return int(horizon * batch)

    @torch.inference_mode()
    def collect(self, actor, critic, length):
        lists = {k: [] for k in ("local", "critic", "mask", "action", "logp", "value", "done", "reward")}
        cfg, dev = self.cfg, self.device
        component_sum = np.zeros(4, dtype=np.float64)
        for _ in range(length):
            local, privileged, mask = self.env.observe()
            state = critic_input(local, privileged, cfg.variant)
            logprob = masked(actor, torch.from_numpy(local).to(dev), torch.from_numpy(mask).to(dev)).log_softmax(-1)
            acts = torch.multinomial(logprob.exp().reshape(-1, 4), 1).reshape(cfg.batch, cfg.team_size)
            logp = logprob.gather(-1, acts.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            values = self.norm.denormalize(critic(torch.from_numpy(state).to(dev)).squeeze(-1).cpu().numpy())
            acts = acts.cpu().numpy()
            parts, done = self.env.step(acts.astype(np.int32))
            rewards = mix_rewards(parts, cfg.variant, cfg.weight) * cfg.reward_scale
            for dest, x in zip(lists.values(), (local, state, mask, acts, logp, values, done, rewards)):
                dest.append(x)
            component_sum += parts.mean(axis=(0, 1), dtype=np.float64)
            self.age += 1
            self._reset_lanes(np.flatnonzero(done))
        data = {k: np.stack(v) for k, v in lists.items()}
        local, privileged, _ = self.env.observe()
        bootstrap = self.norm.denormalize(critic(torch.from_numpy(critic_input(local, privileged, cfg.variant)).to(dev))
                                          .squeeze(-1).cpu().numpy())
        adv, returns = gae(data.pop("reward"), data.pop("value"), data.pop("done"), bootstrap, gamma=self.gamma, lam=cfg.lam)
        self.norm.update(returns)
        data["advantage"] = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
        data["returns"] = self.norm.normalize(returns).astype(np.float32)
        buffers = {k: torch.from_numpy(np.ascontiguousarray(v.reshape(-1, *v.shape[3:]))).to(dev) for k, v in data.items()}
        return buffers, component_sum / length


def optimize(actor, critic, opt_actor, opt_critic, data, cfg, entropy_coef, epochs):
    totals, samples = np.zeros(5), 0
    n = len(data["action"])
    for _ in range(epochs):
        for idx in torch.randperm(n, device=data["action"].device).split(cfg.minibatch):
            batch = {k: v[idx] for k, v in data.items()}
            logp_all = F.log_softmax(masked(actor, batch["local"], batch["mask"]), dim=-1)
            new_logp = logp_all.gather(-1, batch["action"].unsqueeze(-1)).squeeze(-1)
            entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
            log_ratio = new_logp - batch["logp"]
            ratio = log_ratio.exp()
            adv = batch["advantage"]
            actor_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            opt_actor.zero_grad(set_to_none=True)
            (actor_loss - entropy_coef * entropy).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt_actor.step()
            value_loss = 0.5 * F.mse_loss(critic(batch["critic"]).squeeze(-1), batch["returns"])
            opt_critic.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_critic.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
                clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean()
            count = len(idx)
            totals += np.array([actor_loss.item(), value_loss.item(), entropy.item(), kl.item(), clipfrac.item()]) * count
            samples += count
    return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), (totals / samples).tolist()))


class MapPolicy:
    """Decentralized execution on CPU or GPU; the same sampling rule as lunar.learn.Policy."""
    recurrent = False

    def __init__(self, actor, device="cpu"):
        self.actor, self.device = actor, device

    def scores(self, local, mask):
        return masked(self.actor, local.to(self.device), mask.to(self.device)).cpu()

    @torch.inference_mode()
    def act(self, local, mask, uniforms):
        probs = self.scores(torch.from_numpy(local), torch.from_numpy(mask)).softmax(-1).numpy().astype(np.float64)
        cdf = np.cumsum(probs / probs.sum(-1, keepdims=True), axis=-1)
        cdf[..., -1] = 1.0
        return (uniforms[..., None] >= cdf).sum(-1).astype(np.int32)


def evaluate(maps, policy, coord, *, horizon=512, seed=993017, batch=64, kwargs=None):
    kwargs = kwargs or {}
    team = kwargs.get("team_size", 3)
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start + batch]
        ids = range(start, start + len(chunk))
        with MapAdvisedEnv(len(chunk), coord=coord, horizon=horizon, **kwargs) as env:
            env.reset(chunk)
            for u in uniforms_for(seed, ids, horizon, team):
                local, mask = env.local()
                _, done = env.step(policy.act(local, mask, u))
                if done.all():
                    break
            final = env.metrics()
        for lane, map_id in enumerate(ids):
            rows.append({"map": map_id, "map_hash": hashlib.sha256(chunk[lane]).hexdigest(),
                         **{k: float(v[lane]) for k, v in final.items()}})
    return rows


def train(output, *, coord, variant="shared", seed=11, steps=8388608, width=128, critic_hidden=128, horizon=512,
          batch=64, rollout=32, minibatch=1024, epochs=4, lr=5e-4, entropy=(.01, .001), prior=(0., 2., 0., 0.),
          train_pool="data/train64.npz", val_pool="data/val64.npz", eval_every=524288, device="cpu",
          gamma=0.99, lam=0.95):
    out = Path(output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(train_pool=train_pool, val_pool=val_pool, output=str(out), variant=variant, seed=seed, steps=steps,
                 batch=batch, rollout=rollout, horizon=horizon, hidden=width, lr=lr, entropy=entropy[0],
                 minibatch=minibatch, eval_every=eval_every, epochs=epochs, lam=lam)
    cfg.check()
    pool, val = load_pool(train_pool), load_pool(val_pool)
    if not {m.tobytes() for m in pool}.isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = {**provenance(cfg), "trainer": "lunar.mapnet", "actor": "MapActor", "width": width,
            "critic": "SliceCritic", "critic_hidden": critic_hidden, "advice": "coord", "coord_rule": coord,
            "prior_init": list(prior), "observation": f"{FEATS} features + {CROP}x{CROP}x7 crop + 8x{GRID}x{GRID} planes",
            "lr_schedule": "linear to 0", "entropy_schedule": list(entropy), "actor_clip": 0.5, "critic_clip": 10.0,
            "value_norm": True, "desync": True, "device": device, "gamma": gamma, "lam": lam,
            "action_space": "all physically valid actions",
            "selection": "best.pt = maximum mean validation coverage_auc; last.pt = final weights"}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    norm = ValueNorm()
    with MapAdvisedEnv(batch, coord=coord, horizon=horizon) as env:
        collector = MapCollector(env, pool, cfg, norm, device, gamma)
        actor = MapActor(width, prior).to(device)
        critic = SliceCritic(critic_hidden).to(device)
        torch.save(actor.state_dict(), out / "init.pt")
        opt_actor = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
        opt_critic = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)
        policy = MapPolicy(actor, device)
        warmup = collector.desync(actor)

        def validate():
            actor.eval()
            rows = evaluate(val, policy, coord, horizon=horizon, seed=cfg.val_seed)
            actor.train()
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
            stats = optimize(actor, critic, opt_actor, opt_critic, data, cfg, ent, epochs)
            old, tick = tick, tick + length * batch
            append_csv(out / "training.csv", {"steps": tick, "team": reward[0], "lr": lr * (1 - frac), "entropy_coef": ent,
                                               "prior": actor.prior.detach().cpu().tolist(), **stats})
            if tick // eval_every == old // eval_every and tick < steps:
                continue
            metrics = validate()
            append_csv(out / "validation.csv", {"steps": tick, **metrics})
            score = metrics["coverage_auc"]
            model = dict(actor={k: v.cpu() for k, v in actor.state_dict().items()}, width=width, steps=tick, seed=seed,
                         variant=variant, horizon=horizon, validation_auc=score, trainer="mapnet", coord=coord,
                         prior=list(prior))
            if score > best:
                best = score
                save_atomic(model, out / "best.pt")
            print(f"mapnet {variant} {seed} step {tick} area {score:.4f} best {best:.4f} "
                  f"{(time.perf_counter() - start) / 60:.1f} min", flush=True)
        save_atomic({**model, "critic": {k: v.cpu() for k, v in critic.state_dict().items()},
                     "value_norm": norm.state()}, out / "last.pt")
    (out / "complete.json").write_text(json.dumps({"seed": seed, "joint_steps": tick, "warmup_steps": warmup,
                                                   "training_seconds": time.perf_counter() - start,
                                                   "validation_best": float(best)}, indent=2) + "\n")


def load(path, device="cpu"):
    model = torch.load(path, map_location="cpu", weights_only=False)
    actor = MapActor(model["width"], tuple(model["prior"]))
    actor.load_state_dict(model["actor"])
    return MapPolicy(actor.to(device).eval(), device), model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--coord-spec", default=None)
    p.add_argument("--variant", default="shared")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=8388608)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--prior-vec", default="0,2,0,0")
    p.add_argument("--eval-every", type=int, default=524288)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--no-coord-vote", action="store_true", help="no hand-rule input (proposal-faithful CNN arm)")
    a = p.parse_args()
    coord = None if a.no_coord_vote else json.loads(Path(a.coord_spec).read_text())["winner"]
    train(a.output, coord=coord, variant=a.variant, seed=a.seed, steps=a.steps, width=a.width, epochs=a.epochs,
          batch=a.batch, lr=a.lr, prior=tuple(float(x) for x in a.prior_vec.split(",")), eval_every=a.eval_every,
          device=a.device, gamma=a.gamma, lam=a.lam)


if __name__ == "__main__":
    main()
