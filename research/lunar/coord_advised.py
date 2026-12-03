"""Advice from both the frontier planners and the teammate-aware hand rule, as observation only.

The actor sees the rover's 96 own-map features, one-hot votes from the Q=4/32/128 frontier planners and
one-hot votes from the teammate-aware hand rule (native/coord.cpp, with fixed parameters chosen by the
hand search). All four votes are computed from the rover's own knowledge, so the learner has exactly
the information the hand rules use. Every physically valid action stays available. The actor's logits
are an MLP residual plus learnable per-vote weights, initialised to prefer the hand rule's suggestion.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import METRICS, OBS_DIM
from .env_coord import CoordBatchEnv as BatchEnv
from .evaluate import uniforms_for
from .hand_coord import params as coord_params
from .learn import Policy, network

DIM = OBS_DIM + 16
EYE = np.eye(4, dtype=np.float32)


class CoordAdvisedEnv(BatchEnv):
    def __init__(self, batch_size, *, coord, q=32, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.q, self.coord_values, self._tick, self._cache = q, coord_params(coord), 0, None

    def votes(self):
        # The hand rule keeps per-rover plan memory, so query it once per tick and reuse the answer.
        if self._cache is None or self._cache[0] != self._tick:
            proposals = np.stack([self.heuristic(q) for q in (4, self.q, 128)] + [self.coord(self.coord_values)], axis=-1)
            self._cache = (self._tick, EYE[proposals].reshape(*proposals.shape[:-1], 16))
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
        return np.concatenate((local, self.votes()), axis=-1), privileged, mask

    def local(self):
        local, mask = super().local()
        return np.concatenate((local, self.votes()), axis=-1), mask


class CoordActor(nn.Module):
    def __init__(self, hidden=64, prior=(0., 0., 0., 3.)):
        super().__init__()
        self.residual = network(DIM, hidden, 4, .01)
        self.prior = nn.Parameter(torch.tensor(prior, dtype=torch.float32))

    def forward(self, x):
        votes = x[..., OBS_DIM:].reshape(*x.shape[:-1], 4, 4)
        return self.residual(x) + (self.prior[:, None] * votes).sum(-2)


def evaluate(maps, policy, coord, *, horizon=512, seed=993017, batch=64, controller="learned"):
    """controller: learned, or rule (follow the hand rule's vote exactly)."""
    rows = []
    for start in range(0, len(maps), batch):
        chunk = maps[start:start + batch]
        ids = range(start, start + len(chunk))
        with CoordAdvisedEnv(len(chunk), coord=coord, horizon=horizon) as env:
            env.reset(chunk)
            for u in uniforms_for(seed, ids, horizon, 3):
                local, mask = env.local()
                if controller == "learned":
                    actions = policy.act(local, mask, uniforms=u)
                else:
                    actions = local[..., OBS_DIM + 12:].argmax(-1).astype(np.int32)
                _, done = env.step(actions)
                if done.all():
                    break
            final = env.metrics()
        for lane, map_id in enumerate(ids):
            rows.append({"map": map_id, "map_hash": hashlib.sha256(chunk[lane]).hexdigest(),
                         **{k: float(v[lane]) for k, v in final.items()}})
    return rows


def load(path):
    model = torch.load(path, map_location="cpu", weights_only=False)
    actor = CoordActor(model["hidden"])
    actor.load_state_dict(model["actor"])
    return Policy(actor.eval()), model
