"""Shared-policy MAPPO and IPPO for the batched lunar mapping environment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("shared", "flat", "difference", "shaping", "full", "ippo", "recurrent")
GAMMA = 0.99  # Must match the simulator's finite-horizon potential.


def mix_rewards(parts: np.ndarray, variant: str, weight: float) -> np.ndarray:
    """Components from the same physical transition, prior to common PPO scaling."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown reward variant {variant!r}")
    team, difference, shaping, flat = np.moveaxis(parts, -1, 0)
    if variant == "flat":
        return flat
    reward = team
    if variant in ("difference", "full", "ippo", "recurrent"):
        reward = (1 - weight) * team + weight * difference
    if variant in ("shaping", "full", "ippo", "recurrent"):
        reward = reward + shaping
    return reward


def gae(rewards, values, dones, bootstrap, gamma=GAMMA, lam=0.95):
    """Time-major arrays. A completed or timed-out finite-horizon task has zero continuation."""
    advantages = np.empty_like(values)
    running = np.zeros_like(bootstrap)
    next_value = bootstrap
    for t in reversed(range(len(rewards))):
        continuation = (~dones[t, :, None]).astype(np.float32)
        delta = rewards[t] + gamma * continuation * next_value - values[t]
        running = delta + gamma * lam * continuation * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


def network(inputs: int, hidden: int, outputs: int, output_gain: float) -> nn.Sequential:
    layers = nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, outputs),
    )
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, output_gain if i == len(layers) - 1 else 2**0.5)
            nn.init.zeros_(layer.bias)
    return layers


def masked_logits(actor, local, mask):
    return actor(local).masked_fill(~mask, -1e9)


class Policy:
    """Decentralized execution. The critic and privileged features are unnecessary."""

    recurrent = False

    def __init__(self, actor):
        self.actor = actor

    def reset(self, done=None):
        """Feedforward policies carry no state across decisions."""

    def scores(self, local, mask):
        return masked_logits(self.actor, local, mask)

    @torch.inference_mode()
    def act(self, local: np.ndarray, mask: np.ndarray, rng=None, *, uniforms=None) -> np.ndarray:
        scores = self.scores(torch.from_numpy(local), torch.from_numpy(mask))
        if uniforms is None and rng is None:
            return scores.argmax(-1).numpy().astype(np.int32)
        if uniforms is None:
            uniforms = rng.random(scores.shape[:-1])
        if np.shape(uniforms) != tuple(scores.shape[:-1]):
            raise ValueError("Expected one uniform variate per rover")
        # The final positive-probability action also absorbs float32 roundoff.
        probs = scores.softmax(-1).numpy().astype(np.float64)
        cumulative = np.cumsum(probs / probs.sum(-1, keepdims=True), axis=-1)
        cumulative[..., -1] = 1.0
        return (uniforms[..., None] >= cumulative).sum(-1).astype(np.int32)


def load_policy(path: str | Path) -> Policy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = new_policy(checkpoint["local_dim"], checkpoint["hidden"], checkpoint.get("variant", "full"))
    policy.actor.load_state_dict(checkpoint["actor"])
    policy.actor.eval()
    return policy


def new_policy(inputs, hidden, variant):
    if variant == "recurrent":
        from .recurrent import RecurrentActor, RecurrentPolicy
        return RecurrentPolicy(RecurrentActor(inputs, hidden))
    return Policy(network(inputs, hidden, 4, 0.01))


@dataclass
class Config:
    train_pool: str
    val_pool: str
    output: str
    variant: str = "full"
    seed: int = 0
    steps: int = 131072
    batch: int = 32
    rollout: int = 32
    horizon: int = 128
    team_size: int = 3
    radio_range: int = 0
    peer_off: bool = False
    auto_send: bool = False
    hidden: int = 64
    lr: float = 0.0005
    epochs: int = 3
    minibatch: int = 1024
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    reward_scale: float = 0.1
    weight: float = 0.75
    lam: float = 0.95
    eval_every: int = 0
    val_batch: int = 64
    val_seed: int = 1729
    threads: int = 1
    resume: bool = False

    def check(self):
        for field in ("steps", "batch", "rollout", "horizon", "team_size", "hidden", "epochs",
                      "minibatch", "val_batch", "threads"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        if self.steps % self.batch:
            raise ValueError("The fixed team-step budget must be a multiple of the batch size")
        if not 0 <= self.weight <= 1 or not 0 <= self.lam <= 1:
            raise ValueError("weight and lam must be in [0, 1]")
        if self.reward_scale <= 0 or self.variant not in VARIANTS or self.eval_every < 0:
            raise ValueError("Invalid reward scale, variant, or evaluation interval")

    def env_args(self):
        return dict(team_size=self.team_size, horizon=self.horizon, radio_range=self.radio_range,
                    peer=not self.peer_off, auto_send=self.auto_send)


def critic_input(local, privileged, variant):
    if variant == "ippo":
        return local
    return np.concatenate((local, privileged), axis=-1)


def validation(policy, maps, cfg):
    """Use the same independent map-indexed action streams at every validation checkpoint."""
    from .env import BatchEnv

    metrics = []
    for start in range(0, len(maps), cfg.val_batch):
        chunk = maps[start:start + cfg.val_batch]
        uniforms = np.stack([
            np.random.default_rng(np.random.SeedSequence([cfg.val_seed, start + j])).random(
                (cfg.horizon, cfg.team_size)
            )
            for j in range(len(chunk))
        ], axis=1)
        with BatchEnv(len(chunk), **cfg.env_args()) as env:
            env.reset(chunk)
            policy.reset()
            for t in range(cfg.horizon):
                local, _, mask = env.observe()
                if policy.recurrent:
                    local = env.reactive()
                _, done = env.step(policy.act(local, mask, uniforms=uniforms[t]))
                if done.all():
                    break
            metrics.append(env.metrics())
    return {("episode_steps" if k == "steps" else k): float(np.concatenate([m[k] for m in metrics]).mean(dtype=np.float64))
            for k in metrics[0]}


class Rollouts:
    """On-policy collector; each complete lane restarts on its own next training map."""

    def __init__(self, env, pool, cfg):
        self.env = env
        self.pool = pool
        self.cfg = cfg
        self.episode = np.zeros(cfg.batch, dtype=np.int64)
        self.indices = np.array([self.map_index(i) for i in range(cfg.batch)])
        self.age = np.zeros(cfg.batch, dtype=np.int64)
        self.history = deque(maxlen=cfg.horizon)
        self.hidden = (torch.zeros(cfg.batch, cfg.team_size, cfg.hidden)
                       if cfg.variant == "recurrent" else None)
        self.env.reset(pool[self.indices])

    def map_index(self, lane):
        seed = np.random.SeedSequence([self.cfg.seed, int(lane), int(self.episode[lane]), 104729])
        return int(np.random.default_rng(seed).integers(len(self.pool)))

    def snapshot(self):
        return {
            "episode": torch.from_numpy(self.episode.copy()), "indices": torch.from_numpy(self.indices.copy()),
            "age": torch.from_numpy(self.age.copy()), "history": [torch.from_numpy(a) for a in self.history],
            "hidden": self.hidden,
        }

    def restore(self, data):
        self.episode = data["episode"].numpy().copy()
        self.indices = data["indices"].numpy().copy()
        self.age = data["age"].numpy().copy()
        self.history.extend(a.numpy() for a in data["history"])
        self.hidden = data.get("hidden")
        maps = self.pool[self.indices]
        self.env.reset(maps)
        max_age = int(self.age.max())
        # Suffix-align the surviving part of each lane's latest episode. Padding
        # actions before that lane's reset are discarded by the reset itself.
        actions = list(self.history)
        for offset in range(max_age, 0, -1):
            restarting = np.flatnonzero(self.age == offset)
            if len(restarting):
                self.env.reset_at(restarting, maps[restarting])
            self.env.step(actions[-offset])
        fresh = np.flatnonzero(self.age == 0)
        if len(fresh):
            self.env.reset_at(fresh, maps[fresh])

    @torch.inference_mode()
    def collect(self, actor, critic, length):
        lists = {k: [] for k in ("local", "critic", "mask", "action", "logp", "value", "done", "reward")}
        component_sum = np.zeros(4, dtype=np.float64)
        cfg = self.cfg
        h0 = self.hidden
        starts = []
        for _ in range(length):
            local, privileged, mask = self.env.observe()
            state = critic_input(local, privileged, cfg.variant)
            if h0 is None:
                scores = masked_logits(actor, torch.from_numpy(local), torch.from_numpy(mask))
            else:
                starts.append(self.age == 0)
                local = self.env.reactive()
                logits, self.hidden = actor.step(torch.from_numpy(local), self.hidden)
                scores = logits.masked_fill(~torch.from_numpy(mask), -1e9)
            logprob = scores.log_softmax(-1)
            # Draw a joint action from the product of rover policies.
            acts = torch.multinomial(logprob.exp().reshape(-1, 4), 1).reshape(cfg.batch, cfg.team_size)
            logp = logprob.gather(-1, acts.unsqueeze(-1)).squeeze(-1).numpy()
            values = critic(torch.from_numpy(state)).squeeze(-1).numpy()
            actions = acts.numpy().astype(np.int32)
            parts, done = self.env.step(actions)
            rewards = mix_rewards(parts, cfg.variant, cfg.weight) * cfg.reward_scale
            transition = (local, state, mask, acts.numpy(), logp, values, done, rewards)
            for dest, x in zip(lists.values(), transition):
                dest.append(x)
            component_sum += parts.mean(axis=(0, 1), dtype=np.float64)
            self.age += 1
            self.history.append(actions)
            finished = np.flatnonzero(done)
            if len(finished):
                if self.hidden is not None:
                    self.hidden[finished] = 0
                self.episode[finished] += 1
                self.age[finished] = 0
                self.indices[finished] = [self.map_index(i) for i in finished]
                self.env.reset_at(finished, self.pool[self.indices[finished]])
        data = {k: np.stack(v) for k, v in lists.items()}
        local, privileged, _ = self.env.observe()
        state = critic_input(local, privileged, cfg.variant)
        bootstrap = critic(torch.from_numpy(state)).squeeze(-1).numpy()
        adv, returns = gae(data.pop("reward"), data.pop("value"), data.pop("done"),
                           bootstrap, lam=cfg.lam)
        data["advantage"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        data["returns"] = returns
        if h0 is None:
            buffers = {k: torch.from_numpy(v.reshape(-1, *v.shape[3:])) for k, v in data.items()}
        else:
            buffers = {k: torch.from_numpy(v.reshape(length, -1, *v.shape[3:])) for k, v in data.items()}
            buffers["h0"] = h0.reshape(-1, cfg.hidden)
            buffers["starts"] = torch.from_numpy(np.stack(starts).repeat(cfg.team_size, axis=1))
        return buffers, component_sum / length


def update_minibatch(scores, value, batch, params, optimizer, cfg):
    logp_all = F.log_softmax(scores, dim=-1)
    new_logp = logp_all.gather(-1, batch["action"].unsqueeze(-1)).squeeze(-1)
    entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
    log_ratio = new_logp - batch["logp"]
    ratio = log_ratio.exp()
    adv = batch["advantage"]
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
    actor_loss = -objective.mean()
    value_loss = 0.5 * F.mse_loss(value, batch["returns"])
    loss = actor_loss + cfg.value_coef * value_loss - cfg.entropy * entropy
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(params, 0.5)
    optimizer.step()
    with torch.no_grad():
        kl = ((ratio - 1) - log_ratio).mean()
        clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean()
        return torch.stack((actor_loss, value_loss, entropy, kl, clipfrac)).numpy()


def feedforward_minibatches(actor, data, minibatch):
    for idx in torch.randperm(len(data["action"])).split(minibatch):
        batch = {k: v[idx] for k, v in data.items()}
        yield masked_logits(actor, batch["local"], batch["mask"]), batch


def optimize(actor, critic, optimizer, data, cfg):
    params = [*actor.parameters(), *critic.parameters()]
    totals = np.zeros(5, dtype=np.float64)
    samples = 0
    for _ in range(cfg.epochs):
        if cfg.variant == "recurrent":
            from .recurrent import sequence_minibatches
            minibatches = sequence_minibatches(actor, data, cfg.minibatch)
        else:
            minibatches = feedforward_minibatches(actor, data, cfg.minibatch)
        for scores, batch in minibatches:
            value = critic(batch["critic"]).squeeze(-1)
            stats = update_minibatch(scores, value, batch, params, optimizer, cfg)
            count = batch["action"].numel()
            totals += stats * count
            samples += count
    return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                    (totals / samples).tolist()))


def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def provenance(cfg):
    source = Path(__file__).resolve().parents[1]
    files = sorted([*source.glob("lunar/*.py"), *source.glob("native/*.cpp"), *source.glob("native/*.hpp")])
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "config": asdict(cfg), "gamma": GAMMA, "python": platform.python_version(),
        "torch": str(torch.__version__), "numpy": np.__version__, "platform": platform.platform(),
        "git_revision": revision, "source_sha256": {str(p.relative_to(source)): file_hash(p) for p in files},
        "map_sha256": {role: file_hash(path) for role, path in (("train", cfg.train_pool), ("validation", cfg.val_pool))},
    }


def append_csv(path, record):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=record)
        if new:
            writer.writeheader()
        writer.writerow(record)


def save_atomic(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def train(cfg):
    from .env import BatchEnv
    from .maps import load_pool

    cfg.check()
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    pool, val = load_pool(cfg.train_pool), load_pool(cfg.val_pool)
    if not len(pool) or not len(val):
        raise ValueError("The training and validation map pools must both contain maps")
    if not set(m.tobytes() for m in pool).isdisjoint(m.tobytes() for m in val):
        raise ValueError("Training and validation maps overlap")
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = provenance(cfg)
    metadata_path = output / "run.json"
    last_path = output / "last.pt"
    if cfg.resume:
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        comparable = {k for k in asdict(cfg) if k not in ("output", "resume", "train_pool", "val_pool")}
        if (any(previous["config"][k] != getattr(cfg, k) for k in comparable)
                or previous["map_sha256"] != metadata["map_sha256"]):
            raise ValueError("Resume requires the same experiment configuration and map contents")
    else:
        if any((output / name).exists() for name in ("run.json", "last.pt", "best.pt", "training.csv", "validation.csv")):
            raise FileExistsError(f"Run outputs already exist in {output}. Use --resume or a fresh output directory.")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with BatchEnv(cfg.batch, **cfg.env_args()) as env:
        collector = Rollouts(env, pool, cfg)
        local, privileged, _ = env.observe()
        local_dim = env.reactive().shape[-1] if cfg.variant == "recurrent" else local.shape[-1]
        value_dim = critic_input(local, privileged, cfg.variant).shape[-1]
        policy = new_policy(local_dim, cfg.hidden, cfg.variant)
        actor = policy.actor
        critic = network(value_dim, cfg.hidden, 1, 1.0)
        optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg.lr, eps=1e-5)
        steps = 0
        best_score = -float("inf")
        elapsed_before = 0.0
        if cfg.resume:
            last = torch.load(last_path, map_location="cpu", weights_only=True)
            actor.load_state_dict(last["actor"])
            critic.load_state_dict(last["critic"])
            optimizer.load_state_dict(last["optimizer"])
            collector.restore(last["collector"])
            torch.set_rng_state(last["rng"])
            steps, best_score, elapsed_before = last["steps"], last["best_score"], last["seconds"]
            # Truncate statistics from any update completed after the last durable checkpoint.
            for name in ("training.csv", "validation.csv"):
                path = output / name
                with path.open(newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    fields = reader.fieldnames
                    records = [r for r in reader if int(r["steps"]) <= steps]
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(records)
        else:
            append_csv(output / "validation.csv", {"steps": 0, **validation(policy, val, cfg)})
        if steps == cfg.steps:
            return
        start = time.perf_counter()
        interval = cfg.eval_every or max(cfg.batch, cfg.steps // 4)
        while steps < cfg.steps:
            length = min(cfg.rollout, (cfg.steps - steps) // cfg.batch)
            data, components = collector.collect(actor, critic, length)
            stats = optimize(actor, critic, optimizer, data, cfg)
            prev = steps
            steps += length * cfg.batch
            append_csv(output / "training.csv", {
                "steps": steps, "episodes": int(collector.episode.sum()),
                "team": components[0], "difference": components[1], "shaping": components[2],
                "flat": components[3], **stats,
            })
            if steps // interval == prev // interval and steps != cfg.steps:
                continue
            scores = validation(policy, val, cfg)
            append_csv(output / "validation.csv", {"steps": steps, **scores})
            score = scores["coverage_auc"]
            if not np.isfinite(score):
                raise FloatingPointError(f"Non-finite validation coverage at {steps}")
            model = dict(actor=actor.state_dict(), local_dim=local_dim, hidden=cfg.hidden,
                         steps=steps, seed=cfg.seed, variant=cfg.variant, validation_auc=score)
            if score > best_score:
                best_score = score
                save_atomic(model, output / "best.pt")
            seconds = elapsed_before + time.perf_counter() - start
            save_atomic({**model, "critic": critic.state_dict(), "optimizer": optimizer.state_dict(),
                         "rng": torch.get_rng_state(), "collector": collector.snapshot(),
                         "best_score": best_score, "seconds": seconds}, last_path)
            print(f"{cfg.variant} seed={cfg.seed} steps={steps} validation_auc={score:.4f} "
                  f"best={best_score:.4f} seconds={seconds:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, field in Config.__dataclass_fields__.items():
        option = "--" + name.replace("_", "-")
        if name in ("train_pool", "val_pool", "output"):
            parser.add_argument(option, required=True)
        elif name == "variant":
            parser.add_argument(option, choices=VARIANTS, default=field.default)
        elif isinstance(field.default, bool):
            parser.add_argument(option, action="store_true")
        else:
            parser.add_argument(option, type=type(field.default), default=field.default)
    train(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
