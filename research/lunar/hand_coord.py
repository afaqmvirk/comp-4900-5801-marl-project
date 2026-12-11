"""Search adapter for the native teammate-aware frontier hand rule (native/coord.cpp).

The rule reads only what its rover knows (own map with received maps, upload receipts, radio links,
last-known teammate positions, clock). It is deterministic, so no random draws are used.
Parameter order matches lm_coord: beta, radius, extra, q_send, q_peer, q_home, sweep_k, commit, send_gap.
"""
from __future__ import annotations

import numpy as np

from .env_coord import CoordBatchEnv as BatchEnv

KEYS = ("beta", "radius", "extra", "q_send", "q_peer", "q_home", "sweep_k", "commit", "send_gap")
PROTOTYPE = {"family": "coord", "beta": 1.0, "radius": 20.0, "extra": 2.0, "q_send": 32, "q_peer": 32,
             "q_home": 0, "sweep_k": 3, "commit": 8, "send_gap": 6}


def params(spec):
    return np.array([float(spec[k]) for k in KEYS], dtype=np.float64)


def sample(rng, center=None, scale=1.0):
    def real(lo, hi, key):
        if center is None:
            return float(rng.uniform(lo, hi))
        return float(np.clip(center[key] + rng.normal(0, scale * (hi - lo) / 6), lo, hi))

    def logint(lo, hi, key, off_prob=0.0):
        if center is None:
            if off_prob and rng.random() < off_prob:
                return 0
            return int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        if center[key] == 0:
            return 0 if rng.random() > .25 * scale else int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        value = np.exp(np.log(center[key]) + rng.normal(0, scale * .5))
        return int(round(np.clip(value, lo, hi)))

    def integer(lo, hi, key):
        if center is None:
            return int(rng.integers(lo, hi + 1))
        return int(np.clip(round(center[key] + rng.normal(0, scale * (hi - lo) / 6)), lo, hi))

    # Ranges widened after review: the first std winner sat on the old q_home cap (1024) and q_peer floor (4).
    return {"family": "coord", "beta": real(0, 4, "beta"), "radius": real(2, 64, "radius"),
            "extra": real(.25, 4, "extra"), "q_send": logint(2, 512, "q_send"),
            "q_peer": logint(1, 256, "q_peer", off_prob=.1), "q_home": logint(32, 4096, "q_home", off_prob=.5),
            "sweep_k": integer(0, 9, "sweep_k"), "commit": integer(1, 24, "commit"),
            "send_gap": integer(1, 48, "send_gap")}


def evaluate_maps(maps, spec, map_ids, horizon, draw=None, batch=64):
    from .maps import digest
    rows, ids, prm = [], list(map_ids), params(spec)
    for start in range(0, len(maps), batch):
        chunk, mid = maps[start:start + batch], ids[start:start + batch]
        with BatchEnv(len(chunk), horizon=horizon) as env:
            env.reset(chunk)
            for _ in range(horizon):
                _, done = env.step(env.coord(prm))
                if done.all():
                    break
            final = env.metrics()
        for i, index in enumerate(mid):
            rows.append(dict(map=int(index), map_hash=digest(chunk[i]), **{k: float(v[i]) for k, v in final.items()}))
    return rows


class Family:
    def __call__(self, maps, spec, map_ids, horizon, draw):
        return evaluate_maps(maps, spec, map_ids, horizon)

    def sample(self, rng, center=None, scale=1.0):
        return sample(rng, center, scale)
