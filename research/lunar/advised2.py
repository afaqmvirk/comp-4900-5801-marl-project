"""Advised MAPPO with the standard optimizer details the original trainer lacked.

Same environment, observation, action set, actor and rewards as lunar.advised. Changes, all standard
MAPPO practice (Yu et al., NeurIPS 2022):
- separate Adam optimizers and gradient-norm clipping for actor (0.5) and critic (10);
- running value normalization (the critic predicts normalized returns);
- learning rate annealed linearly to zero and entropy coefficient annealed from 0.01 to 0.001;
- lanes desynchronized by a warm-up so each rollout mixes mission phases;
- optional early stop of PPO epochs when the mean KL exceeds 1.5 x target_kl.
The original lunar.learn and lunar.advised files are unchanged so earlier studies still reproduce.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .advised import DIM, AdvisedActor, AdvisedEnv, evaluate
from .coord_advised import DIM as COORD_DIM, CoordActor, CoordAdvisedEnv, evaluate as coord_evaluate
from .env import CRITIC_DIM, METRICS
from .learn import Config, Policy, Rollouts, append_csv, critic_input, gae, masked_logits, mix_rewards, network, provenance, save_atomic
from .maps import load_pool


class ValueNorm:
    def __init__(self, beta=0.99999):
        self.beta, self.mean, self.sq, self.debias = beta, 0.0, 0.0, 0.0

    def update(self, x):
        b = self.beta
        self.mean = b * self.mean + (1 - b) * float(x.mean())
        self.sq = b * self.sq + (1 - b) * float((x ** 2).mean())
        self.debias = b * self.debias + (1 - b)

    def stats(self):
        d = max(self.debias, 1e-8)
        mean, sq = self.mean / d, self.sq / d
        return mean, float(np.sqrt(max(sq - mean * mean, 1e-4)))

    def normalize(self, x):
        m, s = self.stats()
        return (x - m) / s

    def denormalize(self, x):
        m, s = self.stats()
        return x * s + m

    def state(self):
        return {"mean": self.mean, "sq": self.sq, "debias": self.debias, "beta": self.beta}


class Collector(Rollouts):
    def __init__(self, env, pool, cfg, norm, gamma=0.99, objective="proposal"):
        super().__init__(env, pool, cfg)
        self.norm, self.gamma, self.objective = norm, gamma, objective

    def _reset_lanes(self, lanes):
        if len(lanes):
            self.episode[lanes] += 1
            self.age[lanes] = 0
            self.indices[lanes] = [self.map_index(i) for i in lanes]
            self.env.reset_at(lanes, self.pool[self.indices[lanes]])

    @torch.inference_mode()
    def desync(self, actor):
        """Warm up with the initial actor so that lane i starts training i*H/B ticks into an episode."""
        horizon, batch = self.cfg.horizon, self.cfg.batch
        offsets = (np.arange(batch) * horizon) // batch
        for t in range(horizon):
            local, _, mask = self.env.observe()
            probs = masked_logits(actor, torch.from_numpy(local), torch.from_numpy(mask)).softmax(-1)
            actions = torch.multinomial(probs.reshape(-1, 4), 1).reshape(batch, self.cfg.team_size)
            _, done = self.env.step(actions.numpy().astype(np.int32))
            self.age += 1
            due = np.flatnonzero((horizon - offsets == t + 1) | done)
            self._reset_lanes(due)
        return int(horizon * batch)

    @torch.inference_mode()
    def collect(self, actor, critic, length):
        lists = {k: [] for k in ("local", "critic", "mask", "action", "logp", "value", "done", "reward")}
        cfg = self.cfg
        component_sum = np.zeros(4, dtype=np.float64)
        for _ in range(length):
            local, privileged, mask = self.env.observe()
            state = critic_input(local, privileged, cfg.variant)
            scores = masked_logits(actor, torch.from_numpy(local), torch.from_numpy(mask))
            logprob = scores.log_softmax(-1)
            acts = torch.multinomial(logprob.exp().reshape(-1, 4), 1).reshape(cfg.batch, cfg.team_size)
            logp = logprob.gather(-1, acts.unsqueeze(-1)).squeeze(-1).numpy()
            values = self.norm.denormalize(critic(torch.from_numpy(state)).squeeze(-1).numpy())
            parts, done = self.env.step(acts.numpy().astype(np.int32))
            if self.objective == "area":
                # Each newly delivered target cell earns the fraction of the mission still to run, so the
                # undiscounted return equals the delivered-coverage area endpoint (times |U|).
                rewards = parts[..., 3] * (1.0 - local[..., 72]) * cfg.reward_scale
            else:
                rewards = mix_rewards(parts, cfg.variant, cfg.weight) * cfg.reward_scale
            for dest, x in zip(lists.values(), (local, state, mask, acts.numpy(), logp, values, done, rewards)):
                dest.append(x)
            component_sum += parts.mean(axis=(0, 1), dtype=np.float64)
            self.age += 1
            self._reset_lanes(np.flatnonzero(done))
        data = {k: np.stack(v) for k, v in lists.items()}
        local, privileged, _ = self.env.observe()
        bootstrap = self.norm.denormalize(critic(torch.from_numpy(critic_input(local, privileged, cfg.variant)))
                                          .squeeze(-1).numpy())
        adv, returns = gae(data.pop("reward"), data.pop("value"), data.pop("done"), bootstrap,
                           gamma=self.gamma, lam=cfg.lam)
        self.norm.update(returns)
        data["advantage"] = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
        data["returns"] = self.norm.normalize(returns).astype(np.float32)
        buffers = {k: torch.from_numpy(np.ascontiguousarray(v.reshape(-1, *v.shape[3:]))) for k, v in data.items()}
        return buffers, component_sum / length


def optimize(actor, critic, opt_actor, opt_critic, data, cfg, entropy_coef, epochs, target_kl):
    totals, samples = np.zeros(5), 0
    n = len(data["action"])
    for _ in range(epochs):
        epoch_kl, epoch_n = 0.0, 0
        for idx in torch.randperm(n).split(cfg.minibatch):
            batch = {k: v[idx] for k, v in data.items()}
            logp_all = F.log_softmax(masked_logits(actor, batch["local"], batch["mask"]), dim=-1)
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
            value = critic(batch["critic"]).squeeze(-1)
            value_loss = 0.5 * F.mse_loss(value, batch["returns"])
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
            epoch_kl += kl.item() * count
            epoch_n += count
        if target_kl and epoch_kl / epoch_n > 1.5 * target_kl:
            break
    return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), (totals / samples).tolist()))


def train(output, *, variant="full", seed=11, steps=8388608, hidden=64, critic_hidden=128, horizon=512,
          batch=64, rollout=32, minibatch=1024, epochs=4, lr=5e-4, entropy=(.01, .001), target_kl=0.0,
          train_pool="data/train64.npz", val_pool="data/val64.npz", eval_every=524288, prior=2.0,
          desync=True, advice="planner", coord=None, coord_prior=3.0, gamma=0.99, lam=0.95, objective="proposal",
          prior_vec=None):
    out = Path(output)
    if (out / "run.json").exists():
        raise FileExistsError(f"Existing run at {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(train_pool=train_pool, val_pool=val_pool, output=str(out), variant=variant, seed=seed,
                 steps=steps, batch=batch, rollout=rollout, horizon=horizon, hidden=hidden, lr=lr,
                 entropy=entropy[0], minibatch=minibatch, eval_every=eval_every, epochs=epochs, lam=lam)
    cfg.check()
    pool, val = load_pool(train_pool), load_pool(val_pool)
    if not {m.tobytes() for m in pool}.isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = {**provenance(cfg), "trainer": "lunar.advised2", "actor": "AdvisedActor", "critic_hidden": critic_hidden,
            "advice": advice, "coord_rule": coord, "gamma": gamma, "lam": lam, "objective": objective,
            "prior_init": [0., prior, 0.] if advice == "planner" else list(prior_vec or (0., 0., 0., coord_prior)),
            "lr_schedule": "linear to 0", "entropy_schedule": list(entropy),
            "actor_clip": 0.5, "critic_clip": 10.0, "value_norm": True, "desync": desync, "target_kl": target_kl,
            "action_space": "all physically valid actions",
            "selection": "best.pt = maximum mean validation coverage_auc; last.pt = final weights"}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    norm = ValueNorm()
    if advice == "coord":
        env_ctx, dim = CoordAdvisedEnv(batch, coord=coord, horizon=horizon), COORD_DIM
    else:
        env_ctx, dim = AdvisedEnv(batch, horizon=horizon), DIM
    with env_ctx as env:
        collector = Collector(env, pool, cfg, norm, gamma, objective)
        actor = (AdvisedActor(hidden, (0., prior, 0.)) if advice == "planner"
                 else CoordActor(hidden, tuple(prior_vec or (0., 0., 0., coord_prior))))
        critic = network(dim + CRITIC_DIM, critic_hidden, 1, 1.0)
        opt_actor = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
        opt_critic = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)
        policy = Policy(actor)
        warmup = collector.desync(actor) if desync else 0

        def validate():
            if advice == "coord":
                rows = coord_evaluate(val, policy, coord, horizon=horizon, seed=cfg.val_seed)
            else:
                rows = evaluate(val, policy, horizon=horizon, seed=cfg.val_seed)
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
            stats = optimize(actor, critic, opt_actor, opt_critic, data, cfg, ent, epochs, target_kl)
            old, tick = tick, tick + length * batch
            append_csv(out / "training.csv", {"steps": tick, "team": reward[0], "difference": reward[1],
                                               "lr": lr * (1 - frac), "entropy_coef": ent,
                                               "value_mean": norm.stats()[0], "value_std": norm.stats()[1],
                                               "prior": actor.prior.detach().tolist(), **stats})
            if tick // eval_every == old // eval_every and tick < steps:
                continue
            metrics = validate()
            append_csv(out / "validation.csv", {"steps": tick, **metrics})
            score = metrics["coverage_auc"]
            model = dict(actor=actor.state_dict(), hidden=hidden, depth=2, steps=tick, seed=seed, variant=variant,
                         horizon=horizon, validation_auc=score, trainer="advised2", advice=advice, coord=coord)
            if score > best:
                best = score
                save_atomic(model, out / "best.pt")
            print(f"advised2 {variant} {seed} step {tick} area {score:.4f} best {best:.4f}", flush=True)
        save_atomic({**model, "critic": critic.state_dict(), "value_norm": norm.state()}, out / "last.pt")
    (out / "complete.json").write_text(json.dumps({"seed": seed, "joint_steps": tick, "warmup_steps": warmup,
                                                   "training_seconds": time.perf_counter() - start,
                                                   "validation_best": float(best)}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--variant", default="full")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--steps", type=int, default=8388608)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--critic-hidden", type=int, default=128)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--rollout", type=int, default=32)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--entropy-start", type=float, default=.01)
    p.add_argument("--entropy-end", type=float, default=.001)
    p.add_argument("--target-kl", type=float, default=0.0)
    p.add_argument("--prior", type=float, default=2.0)
    p.add_argument("--eval-every", type=int, default=524288)
    p.add_argument("--no-desync", action="store_true")
    p.add_argument("--advice", choices=["planner", "coord"], default="planner")
    p.add_argument("--coord-spec", help="selected.json whose winner is the hand rule used as advice")
    p.add_argument("--coord-prior", type=float, default=3.0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--objective", choices=["proposal", "area"], default="proposal")
    p.add_argument("--prior-vec", help="initial vote weights Q4,Q32,Q128,coord (coord advice only)")
    a = p.parse_args()
    coord = None
    if a.advice == "coord":
        coord = json.loads(Path(a.coord_spec).read_text())["winner"]
    train(a.output, variant=a.variant, seed=a.seed, steps=a.steps, hidden=a.hidden, critic_hidden=a.critic_hidden,
          horizon=a.horizon, batch=a.batch, rollout=a.rollout, minibatch=a.minibatch, epochs=a.epochs, lr=a.lr,
          entropy=(a.entropy_start, a.entropy_end), target_kl=a.target_kl, eval_every=a.eval_every,
          prior=a.prior, desync=not a.no_desync, advice=a.advice, coord=coord, coord_prior=a.coord_prior,
          gamma=a.gamma, lam=a.lam, objective=a.objective,
          prior_vec=[float(x) for x in a.prior_vec.split(",")] if a.prior_vec else None)


if __name__ == "__main__":
    main()
