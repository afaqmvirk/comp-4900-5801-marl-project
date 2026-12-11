"""Deploy a decentralized one-bit scheduler inside the full rover mapping mission."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .decision_experiment import actor, table_path, Tables, pick
from .evaluate import uniforms_for
from .maps import digest

FEATURES = ("pending_targets", "pending_pois", "direct", "peer", "recent_direct",
            "ticks_since_send", "elapsed_fraction", "known_fraction")
PAIR = ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))
ROOT = Path("results/slot")


class Transfer:
    """Deploy the archived final offline code for the first registered training seed."""
    def __init__(self, seed=121):
        self.path = Path(f"results/decision/relay_offline/runs/{seed}.npz")
        with np.load(self.path) as data:
            self.sender = data["sender"][-1]
            self.receiver = data["receiver"][-1]

    @staticmethod
    def private_type(x):
        value = np.searchsorted([16., 96.], x[:, 0] + 5. * x[:, 1], side="right")
        recovery = np.searchsorted([1./3, 2./3], x[:, 4], side="right")
        return 3 * value + recovery

    def encode(self, context, private):
        return self.sender[context, self.private_type(private)]

    def grant(self, context, private, bit):
        return self.receiver[context, self.private_type(private), bit]


class AlwaysHolder:
    def encode(self, context, private):
        return np.zeros(len(context), dtype=np.uint8)

    def grant(self, context, private, bit):
        return np.zeros(len(context), dtype=bool)


@lru_cache(maxsize=32)
def navigator(seed, method):
    if method in ("hybrid", "hand_nav", "fixed_mix"):
        from .slot_hybrid import load_motor
        return load_motor(seed,method)
    if method == "retuned":
        from .slot_nav import load_motor
        return load_motor(seed)
    if method == "compressed":
        with np.load(table_path("primitive", seed)) as tab:
            return Tables("primitive", tab["sums"], tab["counts"])
    if method not in ("trained", "reset"):
        raise ValueError(f"Unknown movement policy {method}")
    return actor("primitive", seed, trained=method == "trained")


def motor_commands(method, model, local, mask, u):
    if method == "compressed":
        p = model.probabilities(local, mask)[..., :3]
        return pick(p, u)
    motors = mask.copy()
    motors[..., 3] = False
    return model.act(local, motors, uniforms=u)


def as_bit(raw, n):
    a = np.asarray(raw)
    if a.shape != (n,) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected one binary decision for each lane")
    return a.astype(np.uint8)


def slot_inputs(info, local, history, last_ticks, t, horizon):
    n, rovers = info["pending"].shape
    return np.stack((info["pending"], info["pending_poi"], info["direct"], info["peer"],
                     history, t - last_ticks, np.full((n, rovers), t/horizon),
                     local[..., 84]), axis=-1)


def evaluate(maps, policy, *, navigator_seed=101, draw=331711, period=8, horizon=512,
             movement="trained", map_ids=None, batch=64, bit_mode="true", motor_policy=None,
             bit_rates=None, probe=None):
    from .slot_env import SlotEnv
    torch.set_num_threads(1)
    ids = np.arange(len(maps)) if map_ids is None else np.asarray(map_ids)
    if ids.shape != (len(maps),) or not len(maps) or period < 1 or horizon < 1:
        raise ValueError("Invalid mission arguments")
    model = motor_policy if motor_policy is not None else navigator(navigator_seed, movement)
    result = []
    for start in range(0, len(ids), batch):
        chunk = maps[start:start+batch]
        mid = ids[start:start+batch]
        n = len(chunk)
        bit_ones = np.zeros(n, int)
        contested = np.zeros(n, int)
        requested_wins = np.zeros(n, int)
        drops = np.zeros(n, int)
        motor_draws = uniforms_for(draw, mid, horizon, 3)
        rng_draws = uniforms_for(draw + 64133, mid, horizon//period + 1, 1)
        with SlotEnv(n, horizon=horizon, period=period) as env:
            env.reset(chunk)
            last_ticks = np.zeros((n, 3), int)
            ring = np.zeros((16, n, 3), dtype=np.int16)
            direct_sum = np.zeros((n, 3), dtype=np.int16)
            finished = np.zeros(n, bool)
            for t, u in enumerate(motor_draws):
                local, mask = env.local()
                direct = (local[..., 81] > .5).astype(np.int16)
                direct_sum += direct - ring[t%16]
                ring[t%16] = direct
                if hasattr(model, "motor"):
                    motor = model.motor(env, local, mask, u)
                else:
                    motor = motor_commands(movement, model, local, mask, u)
                grant = np.zeros(n, dtype=np.int32)
                if (t+1)%period == 0:
                    info = env.slot()
                    a, b = PAIR[(t//period)%len(PAIR)]
                    due = np.asarray(info["due"], dtype=bool) & ~finished
                    if not (np.all(info["requester"][due] == a) and np.all(info["holder"][due] == b)):
                        raise ValueError("Native/Python slot rotation mismatch")
                    can_a = info["eligible"][:, a].astype(bool)
                    can_b = info["eligible"][:, b].astype(bool)
                    both = due & can_a & can_b
                    x = slot_inputs(info, local, direct_sum/min(16, t+1), last_ticks, t, horizon)
                    c = np.full(n, int(t >= horizon/2), int)
                    bit = as_bit(policy.encode(c, x[:, a]), n)
                    if probe is not None:
                        probe(t//period,both,bit)
                    if bit_mode == "silence":
                        bit = np.zeros_like(bit)
                    elif bit_mode == "coin":
                        bit = (rng_draws[t//period,:,0] >= .5).astype(np.uint8)
                    elif bit_mode == "resampled":
                        if bit_rates is None or len(bit_rates) != horizon//period:
                            raise ValueError("Missing training-fitted one frequencies")
                        bit = (rng_draws[t//period,:,0] < bit_rates[t//period]).astype(np.uint8)
                    elif bit_mode != "true":
                        raise ValueError(f"Unknown bit mode {bit_mode}")
                    grant = as_bit(policy.grant(c, x[:, b], bit), n).astype(np.int32)
                    sender_a = due & can_a & (~can_b | (grant == 1))
                    sender_b = due & can_b & (~can_a | (grant == 0))
                    last_ticks[sender_a, a] = t+1
                    last_ticks[sender_b, b] = t+1
                    bit_ones += both * bit
                    contested += both
                    requested_wins += both & (grant == 1)
                    drops += due & ~can_a & ~can_b
                _, finished = env.step(motor, grant)
                if finished.all():
                    break
            metrics = env.metrics()
            audit = env.audit()
            for i, map_id in enumerate(mid):
                cells = int(audit["delivered"][i])
                points = int(audit["delivered_poi"][i])
                targets, pois = int(audit["target"][i]), int(audit["poi_count"][i])
                if not np.isclose(cells/targets, metrics["coverage"][i]) or not np.isclose(points/pois, metrics["poi_coverage"][i]):
                    raise ValueError("Lander counts disagree with canonical simulator metrics")
                n_send = int(metrics["sends"][i])
                if n_send != int(audit["granted"][i].sum()) or n_send > horizon//period:
                    raise ValueError("Shared-slot quota violated")
                result.append(dict(map=int(map_id), map_hash=digest(chunk[i]), draw=draw,
                                   unique_cells=cells, unique_pois=points, target=targets, total_pois=pois,
                                   objective=.5*(cells/targets + points/pois), contested=int(contested[i]),
                                   requester_wins=int(requested_wins[i]), bit_one=int(bit_ones[i]),
                                   empty_slots=int(drops[i]), **{k:float(v[i]) for k,v in metrics.items()}))
    return result
