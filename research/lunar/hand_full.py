"""Full-action hand rules: the same information and the same action set as the advised learner.

A FullHand controller reads only what its rover knows: the 96 own-map features and physical action mask
from BatchEnv.local, the three frontier-planner suggestions (Q=4, Q=32, Q=128) computed from the rover's
own map, and its own record of what it last sent. Every rover runs the same rule independently. There
are no territories, roles, waypoints or routes. Unlike lunar.decision_baselines, motor actions are not
limited to planner suggestions, so hand rules can sweep forward, turn away from teammates, and so on.

Feature indices used (see native/features.cpp): 36..71 global 3x3 blocks (known, hazard, POI, pending),
72 clock, 73/74 position, 77..80 heading one-hot, 81 lander link, 82 peer link, 84 known fraction,
86 obstacle ahead, 90/91/92 nearest last-known peer (forward, right, present), 93 last forward failed,
95 stalled.
"""
from __future__ import annotations

import numpy as np

from .env import BatchEnv

QS = (4, 32, 128)
DX = np.array([0, 1, 0, -1])
DY = np.array([-1, 0, 1, 0])
DENSE_KEYS = ("region_known", "sweep_prob", "sweep_until", "repel_prob", "peer_gain")

SPACE = {
    "early_q": ("choice", QS), "late_q": ("choice", QS),
    "switch_time": ("real", .2, 1.0), "switch_known": ("real", .4, 1.0),
    "unstick": ("choice", (True, False)),
    "sweep": ("choice", (True, False)), "look": ("real", 4, 24), "region_known": ("real", .05, .6),
    "sweep_until": ("real", .1, 1.0), "sweep_prob": ("real", .3, 1.0),
    "repel": ("choice", (True, False)), "repel_radius": ("real", 2, 20), "repel_prob": ("real", .1, 1.0),
    "peer_gain": ("real", 4, 128), "peer_age": ("real", 1, 32), "new_peer_age": ("real", 4, 64),
    "new_peer_frac": ("real", 0, 1), "lander_on": ("choice", (True, False)), "lander_gain": ("real", 16, 256),
    "lander_age": ("real", 4, 64),
    "dense_on": ("choice", (True, False)), "dense_cut": ("real", .12, .30),
    "d_region_known": ("real", .05, .6), "d_sweep_prob": ("real", .3, 1.0), "d_sweep_until": ("real", .1, 1.0),
    "d_repel_prob": ("real", .1, 1.0), "d_peer_gain": ("real", 4, 128),
    "mixer_on": ("choice", (True, False)), "mixer_after": ("real", .05, 1.0),
    "v0": ("real", -3, 8), "v1": ("real", -3, 8), "v2": ("real", -3, 8),
    "forward_bias": ("real", -1, 4), "send_bias": ("real", -6, 4),
}


def sample(rng, center=None, scale=1.0, fixed=None):
    spec = {"family": "full"}
    for key, kind in SPACE.items():
        if kind[0] == "choice":
            options = kind[1]
            if center is not None and rng.random() > .25 * scale:
                spec[key] = center[key]
            else:
                spec[key] = options[rng.integers(len(options))]
        else:
            lo, hi = kind[1], kind[2]
            if center is None:
                spec[key] = float(rng.uniform(lo, hi))
            else:
                spec[key] = float(np.clip(center[key] + rng.normal(0, scale * (hi - lo) / 6), lo, hi))
        if isinstance(spec[key], np.generic):
            spec[key] = spec[key].item()
    spec.update(fixed or {})
    return spec


class FullHand:
    def __init__(self, env, spec):
        self.env, self.p = env, spec
        shape = (env.batch_size, env.team_size)
        self.t = 0
        self.last_shared = np.zeros(shape)
        self.last_report = np.full(shape, -10 ** 6)
        self.prev_peer = np.zeros(shape, dtype=bool)

    def value(self, key, dense):
        if self.p.get("dense_on") and key in DENSE_KEYS:
            return np.where(dense, self.p["d_" + key], self.p[key])
        return self.p[key]

    def actions(self, u):
        p = self.p
        local, phys = BatchEnv.local(self.env)
        prop = self.env.proposals()
        u2 = np.modf(u * 9973.0)[0]
        clock, known = local[..., 72], local[..., 84]
        blocks = local[..., 36:72].reshape(*local.shape[:-1], 9, 4)
        hazard_frac = blocks[..., 1].sum(-1) / np.maximum(blocks[..., 0].sum(-1), 1e-6)
        dense = hazard_frac >= p.get("dense_cut", 1.0)
        late = (clock >= p["switch_time"]) | (known >= p["switch_known"])
        act = np.where(late, prop[..., QS.index(p["late_q"])], prop[..., QS.index(p["early_q"])]).astype(np.int32)
        front_blocked = local[..., 86] > .5
        if p["unstick"]:
            act[(local[..., 95] >= .875) & ~front_blocked] = 2
        if p["sweep"]:
            head = local[..., 77:81].argmax(-1)
            look = p["look"] / 63.
            ax = np.clip(local[..., 73] + DX[head] * look, 0, .999)
            ay = np.clip(local[..., 74] + DY[head] * look, 0, .999)
            block = (np.floor(ay * 3) * 3 + np.floor(ax * 3)).astype(int)
            region_known = np.take_along_axis(blocks[..., 0], block[..., None], -1)[..., 0]
            turn = (act == 0) | (act == 1)
            keep = (turn & ~front_blocked & (local[..., 93] < .5) & (local[..., 95] < .124)
                    & (region_known < self.value("region_known", dense))
                    & (clock < self.value("sweep_until", dense)) & (u < self.value("sweep_prob", dense)))
            act[keep] = 2
        if p["repel"]:
            fwd, right = local[..., 90] * 63, local[..., 91] * 63
            near = (local[..., 92] > .5) & (fwd > 0) & (np.abs(fwd) + np.abs(right) <= p["repel_radius"])
            away = np.where(right > 0, 0, 1)
            cond = near & (act == 2) & (u2 < self.value("repel_prob", dense))
            act[cond] = away[cond]
        peer, lander = local[..., 82] > .5, local[..., 81] > .5
        new_data = (known - self.last_shared) * 4096
        age = self.t - self.last_report
        gain = self.value("peer_gain", dense)
        new_peer = peer & ~self.prev_peer & (age >= p["new_peer_age"])
        share = peer & (age >= p["peer_age"]) & ((new_data >= gain) | (new_peer & (new_data >= p["new_peer_frac"] * gain)))
        if p["lander_on"]:
            share |= lander & (age >= p["lander_age"]) & (new_data >= p["lander_gain"])
        act[share & phys[..., 3]] = 3
        if p["mixer_on"] and self.t >= p["mixer_after"] * self.env.horizon:
            votes = np.eye(4)[prop]
            mask = votes.any(axis=-2) & phys
            mask[..., 3] |= phys[..., 3]
            logits = p["v0"] * votes[..., 0, :] + p["v1"] * votes[..., 1, :] + p["v2"] * votes[..., 2, :]
            logits[..., 2] += p["forward_bias"]
            logits[..., 3] += p["send_bias"]
            weights = np.exp(logits) * mask
            cdf = (weights / weights.sum(-1, keepdims=True)).cumsum(-1)
            cdf[..., -1] = 1.
            act = (u[..., None] >= cdf).sum(-1).astype(np.int32)
        act[(act == 3) & ~phys[..., 3]] = 2
        sent = act == 3
        self.last_shared[sent] = known[sent]
        self.last_report[sent] = self.t
        self.prev_peer = peer
        self.t += 1
        return act


def evaluate_maps(maps, spec, map_ids, horizon, draw, batch=64):
    """One row per map, using the per-map uniform streams shared by every controller."""
    from .evaluate import uniforms_for
    from .hybrid import GuidedEnv
    from .maps import digest
    rows = []
    ids = list(map_ids)
    for start in range(0, len(maps), batch):
        chunk, mid = maps[start:start + batch], ids[start:start + batch]
        with GuidedEnv(len(chunk), q=32, horizon=horizon) as env:
            env.reset(chunk)
            rule = FullHand(env, spec)
            for u in uniforms_for(draw, mid, horizon, 3):
                _, done = env.step(rule.actions(u))
                if done.all():
                    break
            final = env.metrics()
        for i, index in enumerate(mid):
            rows.append(dict(map=int(index), map_hash=digest(chunk[i]),
                             **{k: float(v[i]) for k, v in final.items()}))
    return rows


class Family:
    """Adapter registered in lunar.hand_search.EXTRA."""
    def __call__(self, maps, spec, map_ids, horizon, draw):
        return evaluate_maps(maps, spec, map_ids, horizon, draw)

    def sample(self, rng, center=None, scale=1.0):
        return sample(rng, center, scale)


def adaptive_019_as_full():
    """The original restricted winner expressed in this family with every extension switched off."""
    return {"family": "full", "early_q": 128, "late_q": 32, "switch_time": .75, "switch_known": .93,
            "unstick": True, "sweep": False, "look": 10, "region_known": .2, "sweep_until": 1., "sweep_prob": 1.,
            "repel": False, "repel_radius": 8, "repel_prob": .5, "peer_gain": 32, "peer_age": 6,
            "new_peer_age": 16, "new_peer_frac": .25, "lander_on": False, "lander_gain": 64, "lander_age": 16,
            "dense_on": False, "dense_cut": .2, "d_region_known": .2, "d_sweep_prob": 1., "d_sweep_until": 1.,
            "d_repel_prob": .5, "d_peer_gain": 32, "mixer_on": False, "mixer_after": 1., "v0": -1, "v1": 1,
            "v2": 4, "forward_bias": 1.5, "send_bias": 1.5}


def probe_seeds():
    """Hand-designed starting points (the panel's guarded sweep and its 2,048-tick endgame variant)."""
    base = adaptive_019_as_full()
    sweep = {**base, "sweep": True, "look": 10, "region_known": .2, "sweep_until": .75, "sweep_prob": 1.}
    long = {**sweep, "sweep_until": .125, "mixer_on": True, "mixer_after": .125}
    repel = {**sweep, "repel": True, "repel_radius": 8, "repel_prob": .5}
    return [base, sweep, long, repel]
