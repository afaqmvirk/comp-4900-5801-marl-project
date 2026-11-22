"""Fit a decentralized slot protocol to paired returns of the full mapping simulator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .decision_experiment import checkpoint, file_sha, json_write
from .evaluate import uniforms_for, write_csv
from .maps import load_pool
from .slot_env import SlotEnv, verify_slot_trace
from .slot_mission import PAIR, Transfer, AlwaysHolder, evaluate, motor_commands, navigator, slot_inputs


OUT = Path("results/slot/forkfit")
TRAIN, VALID = Path("data/train64.npz"), Path("data/val64.npz")
NAV, TRAIN_DRAW, VALID_DRAW, SUBSET = 101, 834721, 331711, 120751
TOTAL_MAPS, BATCH, HORIZON, PERIOD = 256, 32, 512, 8
LOOKAHEAD = (0, 16)
ALPHABETS = {"coarse": 9, "rich": 16}
CASES = [(alphabet, future) for alphabet in ALPHABETS for future in LOOKAHEAD]
ENDPOINTS = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois",
             "coverage_auc", "requester_wins", "contested", "bit_one", "relay_cells")


def protocol():
    plan = dict(
        simulator="Three full-size rovers, 64x64 old training terrains, period 8, unlimited unobstructed range",
        clock=HORIZON, maps=TOTAL_MAPS, subset_seed=SUBSET, train_draw=TRAIN_DRAW,
        terrain_files={str(p): file_sha(p) for p in (TRAIN, VALID)},
        navigator_seed=NAV, navigator_hash=file_sha(checkpoint("primitive", NAV)),
        behavior="Original seed-101 motor actor with SEND masked; fair independent grants on every contention",
        fork="Complete-state twins; identical proposed first motors, opposite grants. Later motors use the same uniforms but respond to each branch state. All later grant coins match.",
        score="Requester minus holder change in 0.5*(unique delivered cell fraction + unique delivered POI fraction). Compare immediately and after up to 16 continuation ticks, clipped at deadline.",
        learning="Within each public mission half enumerate all one-bit sender codes modulo complements and fit empirical holder best responses. Unobserved/tied receiver actions keep holder.",
        private_inputs="Current personally unacknowledged known target and POI counts; current direct/peer link; fraction of last 16 observations with direct link. Public mission half. No global delivered ledger deployed.",
        coarse="3 link types (peer only, direct with <=50% recent connectivity, direct with >50%) by 3 load bins at pending+12*pending_POI cutoffs 24,96",
        rich="4 link types (peer only, direct only, both with <=50% recent direct, both with >50%) by 4 load bins at pending+12*pending_POI cutoffs 12,48,144",
        fit_cases=CASES, validation_draw=VALID_DRAW, val_maps=48, controls=["transfer", "always_holder"],
        selection="Among four learned candidates, first highest mean joint final fraction on all validation maps. Independently retain highest coverage and POI-fraction candidates. Rank full mission outcomes only.",
    )
    path = OUT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(plan)):
        raise ValueError("Archived fork fitting plan disagrees with source")
    if not path.exists():
        json_write(path, plan)


def private_code(alphabet, private):
    pending, points, direct, peer, recent = private[:, :5].T
    load = pending + 12*points
    if alphabet == "coarse":
        link = np.where(direct > .5, 1 + (recent > .5).astype(int), 0)
        return 3*link + np.searchsorted([24., 96.], load, side="right")
    if alphabet == "rich":
        link = np.where(direct <= .5, 0, np.where(peer <= .5, 1, 2 + (recent > .5).astype(int)))
        return 4*link + np.searchsorted([12., 48., 144.], load, side="right")
    raise ValueError("Unknown private alphabet")


class ForkPolicy:
    def __init__(self, record):
        self.alphabet = record["alphabet"]
        n = ALPHABETS[self.alphabet]
        self.sender = np.array(record["sender"], np.uint8)
        self.holder = np.array(record["holder"], np.uint8)
        if self.sender.shape != (2, n) or self.holder.shape != (2, n, 2):
            raise ValueError("Invalid fork protocol shape")
        if max(self.sender.max(), self.holder.max()) > 1:
            raise ValueError("Fork protocol requires binary actions")

    def encode(self, context, private):
        return self.sender[context, private_code(self.alphabet, private)]

    def grant(self, context, private, bit):
        return self.holder[context, private_code(self.alphabet, private), bit]


def load_policy(endpoint="objective"):
    seal = json.loads((OUT / "selection.json").read_text())
    path = OUT / (seal["winners"][endpoint] + ".json")
    if file_sha(path) != seal["policy_hashes"][path.stem]:
        raise ValueError("Frozen fork protocol has changed")
    return ForkPolicy(json.loads(path.read_text()))


def endpoint_counts(env):
    a = env.audit()
    return np.stack((a["delivered"], a["delivered_poi"]), axis=-1)


def paired_outcomes(env, both, t, motor, model, move_uniforms, grant_coins):
    """Return lane x horizon x grant x endpoint raw delivered counts."""
    n = len(both)
    ids = np.tile(both, 2)
    with env.clone(ids) as fork:
        fork.step(motor[ids], np.repeat([0, 1], n))
        first = endpoint_counts(fork).reshape(2, n, 2).transpose(1, 0, 2)
        for k in range(t+1, min(HORIZON, t+1+max(LOOKAHEAD))):
            local, mask = fork.local()
            actions = motor_commands("trained", model, local, mask, move_uniforms[k, ids])
            fork.step(actions, grant_coins[k//PERIOD, ids] if (k+1)%PERIOD == 0 else None)
        last = endpoint_counts(fork).reshape(2, n, 2).transpose(1, 0, 2)
    return np.stack((first, last), axis=1)


def collect():
    path = OUT / "training_forks.npz"
    if path.exists():
        return
    ids = np.random.default_rng(SUBSET).choice(1024, TOTAL_MAPS, replace=False)
    pool = load_pool(TRAIN)
    model = navigator(NAV, "trained")
    fields = {k: [] for k in ("map_id", "tick", "private", "totals", "before", "outcomes", "behavior_grant")}
    for start in range(0, len(ids), BATCH):
        group = ids[start:start+BATCH]
        n = len(group)
        us = uniforms_for(TRAIN_DRAW, group, HORIZON, 3)
        coins = (uniforms_for(TRAIN_DRAW+1, group, HORIZON//PERIOD, 1)[:, :, 0] >= .5).astype(np.int32)
        ring = np.zeros((16, n, 3), np.int16)
        direct_sum = np.zeros((n, 3), np.int16)
        last_ticks = np.zeros((n, 3), np.int32)
        with SlotEnv(n, horizon=HORIZON, period=PERIOD) as env:
            env.reset(pool[group])
            a = env.audit()
            totals = np.stack((a["target"], a["poi_count"]), axis=-1)
            for t in range(HORIZON):
                local, mask = env.local()
                motor = motor_commands("trained", model, local, mask, us[t])
                direct = (local[:, :, 81] > .5).astype(np.int16)
                direct_sum += direct - ring[t%16]
                ring[t%16] = direct
                grant = None
                if (t+1)%PERIOD == 0:
                    signal = env.slot()
                    r, h = PAIR[(t//PERIOD)%6]
                    eligible = signal["eligible"]
                    active = signal["due"]
                    both = np.flatnonzero(active & eligible[:, r] & eligible[:, h])
                    grant = coins[t//PERIOD]
                    if len(both):
                        priv = slot_inputs(signal, local, direct_sum/min(16, t+1), last_ticks, t, HORIZON)
                        fields["map_id"].append(group[both])
                        fields["tick"].append(np.full(len(both), t+1, np.int16))
                        fields["private"].append(priv[both][:, [r, h]].astype(np.float32))
                        fields["totals"].append(totals[both])
                        fields["before"].append(endpoint_counts(env)[both])
                        fields["outcomes"].append(paired_outcomes(env, both, t, motor, model, us, coins))
                        fields["behavior_grant"].append(grant[both])
                    send_r = active & eligible[:, r] & (~eligible[:, h] | (grant == 1))
                    send_h = active & eligible[:, h] & (~eligible[:, r] | (grant == 0))
                    last_ticks[send_r, r] = t+1
                    last_ticks[send_h, h] = t+1
                env.step(motor, grant)
        print(f"Collected paired forks on {start+n}/{len(ids)} training maps", flush=True)
    data = {k: np.concatenate(v) for k, v in fields.items()}
    data["training_map_ids"] = ids
    with path.with_suffix(".partial").open("wb") as out:
        np.savez_compressed(out, **data)
    path.with_suffix(".partial").replace(path)


def optimal_bit(difference):
    """Exact empirical code and receiver maximizing net gain over always granting holder."""
    n_sender, n_holder = difference.shape
    full = difference.sum(axis=0)
    best, winner = -np.inf, None
    shift = np.arange(n_sender, dtype=int)
    # Fix first state's bit to zero; complements name the same protocol.
    for start in range(0, 1 << (n_sender-1), 2048):
        indices = 2*np.arange(start, min(start+2048, 1 << (n_sender-1)))
        code = ((indices[:, None] >> shift) & 1).astype(float)
        ones = code @ difference
        zeros = full[None] - ones
        values = (np.maximum(ones, 0) + np.maximum(zeros, 0)).sum(axis=1)
        i = int(np.argmax(values))
        if values[i] > best:
            best = float(values[i])
            winner = code[i].astype(np.uint8)
    replies = np.stack([difference[winner == bit].sum(axis=0) > 0 for bit in range(2)], axis=1)
    return winner, replies.astype(np.uint8), best


def fit():
    with np.load(OUT / "training_forks.npz") as d:
        private, totals, outcomes = d["private"], d["totals"], d["outcomes"]
        phase = ((d["tick"]-1) >= HORIZON//2).astype(int)
        before = d["before"]
        if (outcomes < before[:, None, None, :]).any() or (outcomes > totals[:, None, None, :]).any():
            raise ValueError("Fork delivered counts violate monotonicity or terrain bounds")
        if np.any(outcomes[:, 1] < outcomes[:, 0]):
            raise ValueError("Continuation lost prior deliveries")
        for alphabet, future in CASES:
            size = ALPHABETS[alphabet]
            req, holder = [private_code(alphabet, private[:, i]) for i in range(2)]
            pair = req*size + holder
            at = outcomes[:, LOOKAHEAD.index(future)]
            advantage = ((at[:, 1] - at[:, 0])/totals).mean(axis=1)
            enc, dec, stats = [], [], []
            for c in (0, 1):
                use = phase == c
                sums = np.bincount(pair[use], weights=advantage[use], minlength=size**2).reshape(size, size)
                sender, receiver, value = optimal_bit(sums)
                enc.append(sender.tolist())
                dec.append(receiver.tolist())
                choice = receiver[holder[use], sender[req[use]]]
                achieved = float((choice*advantage[use]).sum())
                if not np.isclose(achieved, value):
                    raise ValueError("Learned deployed protocol disagrees with optimizer")
                stats.append(dict(phase=c, contested=int(use.sum()), occupied_pairs=len(np.unique(pair[use])),
                                  fraction_bit_one=float(sender[req[use]].mean()), fraction_grant=float(choice.mean()),
                                  mean_gain_vs_holder=achieved/int(use.sum()),
                                  blind_receiver_gain=float(np.maximum(sums.sum(axis=0), 0).sum()/use.sum()),
                                  clairvoyant_choice_gain=float(np.maximum(advantage[use], 0).mean())))
            json_write(OUT / f"{alphabet}_{future}.json", dict(alphabet=alphabet, future=future,
                       sender=enc, holder=dec, fit_phases=stats))


def select():
    grids = load_pool(VALID)
    candidates = [f"{name}_{future}" for name, future in CASES]
    evaluated, rows = {}, []
    for name in [*candidates, "transfer", "always_holder"]:
        if name == "transfer":
            policy = Transfer()
        elif name == "always_holder":
            policy = AlwaysHolder()
        else:
            policy = ForkPolicy(json.loads((OUT / f"{name}.json").read_text()))
        raw = evaluate(grids, policy, navigator_seed=NAV, draw=VALID_DRAW)
        rows.extend(dict(candidate=name, **row) for row in raw)
        evaluated[name] = {k: float(np.mean([r[k] for r in raw])) for k in ENDPOINTS}
        print(name, evaluated[name]["objective"], flush=True)
    write_csv(OUT / "validation_by_map.csv", rows)
    write_csv(OUT / "validation.csv", [dict(candidate=k, **v) for k, v in evaluated.items()])
    winners = {metric: max(candidates, key=lambda k: evaluated[k][metric])
               for metric in ("objective", "coverage", "poi_coverage")}
    seal = dict(winners=winners, policy_hashes={k: file_sha(OUT / f"{k}.json") for k in candidates},
                fork_data=file_sha(OUT / "training_forks.npz"), validation=file_sha(OUT / "validation_by_map.csv"),
                protocol=file_sha(OUT / "protocol.json"))
    json_write(OUT / "selection.json", seal)


def check_trace():
    """Reconstruct one preselected validation mission from raw motors, bits and geometry."""
    import csv
    from .maps import digest

    grid = load_pool(VALID)[0]
    model, policy = navigator(NAV, "trained"), load_policy()
    draws = uniforms_for(VALID_DRAW, [0], HORIZON, 3)
    frames = []
    recent = np.zeros((16, 1, 3), np.int16)
    last = np.zeros((1, 3), np.int32)
    with SlotEnv(1, horizon=HORIZON, period=PERIOD) as env:
        env.reset(grid[None])
        for t, uniforms in enumerate(draws):
            local, mask = env.local()
            recent[t%16] = local[:, :, 81] > .5
            before = env.state()
            motor = motor_commands("trained", model, local, mask, uniforms)
            grant, bit = 0, None
            if (t+1)%PERIOD == 0:
                slot = env.slot()
                req, holder = int(slot["requester"][0]), int(slot["holder"][0])
                inputs = slot_inputs(slot, local, recent.sum(axis=0)/min(16, t+1), last, t, HORIZON)
                ctx = np.array([int(t >= HORIZON//2)])
                bit = int(policy.encode(ctx, inputs[:, req])[0])
                grant = int(policy.grant(ctx, inputs[:, holder], np.array([bit]))[0])
            rewards, done = env.step(motor, grant)
            a, m = env.audit(), env.metrics()
            sender = int(a["last_sender"][0])
            if sender >= 0:
                last[0, sender] = t+1
            frames.append(dict(t=t+1, pos=before["pos"][0].tolist(), heading=before["heading"][0].tolist(),
                               motors=motor[0].tolist(), grant=grant, bit=bit, actions=a["last_actions"][0].tolist(),
                               coverage=float(m["coverage"][0]), relay_cells=int(m["relay_cells"][0]),
                               sends=int(m["sends"][0]), team_reward=float(rewards[0, 0, 0])))
            if done[0]:
                break
    trace = dict(terrain=grid.tolist(), terrain_sha256=digest(grid), map=0, draw=VALID_DRAW,
                 navigator=NAV, horizon=HORIZON, period=PERIOD, frames=frames,
                 end_pos=a["pos"][0].tolist(), end_heading=a["heading"][0].tolist(),
                 final_metrics={k: float(v[0]) for k, v in m.items()})
    oracle = verify_slot_trace(trace)
    for key in ("contested", "empty", "single", "slots"):
        if oracle[key] != int(a[key][0]):
            raise ValueError(f"Independent replay disagrees on {key}")
    if oracle["granted"] != a["granted"][0].tolist():
        raise ValueError("Independent replay disagrees on radio allocations")
    selected = json.loads((OUT / "selection.json").read_text())["winners"]["objective"]
    with (OUT / "validation_by_map.csv").open(newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["candidate"] == selected and int(r["map"]) == 0]
    for key in ("coverage", "poi_coverage", "relay_cells", "coverage_auc", "sends"):
        if not np.isclose(oracle[key], float(row[key])):
            raise ValueError(f"Single-lane replay differs from batched validation on {key}")
    tracefile = OUT / "validation_trace.json"
    tracefile.write_text(json.dumps(trace, separators=(",", ":"))+"\n", encoding="utf8")
    json_write(OUT / "validation_trace_check.json", dict(candidate=selected, trace=file_sha(tracefile),
               verified=True, native_unique_cells=int(a["delivered"][0]), native_unique_pois=int(a["delivered_poi"][0]),
               map=0, data_map_hash=digest(grid), **oracle))


def check_bit():
    """Post-selection validation probe. Estimate tickwise message marginals on training forks."""
    policy = load_policy()
    with np.load(OUT / "training_forks.npz") as f:
        ticks = f["tick"]
        bits = policy.encode((ticks > HORIZON//2).astype(int), f["private"][:, 0])
        rates = [float(bits[ticks == tick].mean()) for tick in range(PERIOD, HORIZON+1, PERIOD)]
    if not np.isfinite(rates).all():
        raise ValueError("Cannot estimate per-slot randomized-bit marginals")
    maps = load_pool(VALID)
    all_rows, summaries = [], []
    for mode in ("true", "silence", "coin", "resampled"):
        rows = evaluate(maps, policy, navigator_seed=NAV, draw=VALID_DRAW, bit_mode=mode, bit_rates=rates)
        all_rows.extend(dict(bit_mode=mode, **row) for row in rows)
        summaries.append(dict(bit_mode=mode, **{k: float(np.mean([r[k] for r in rows])) for k in ENDPOINTS}))
    write_csv(OUT / "validation_bits_by_map.csv", all_rows)
    write_csv(OUT / "validation_bits.csv", summaries)
    json_write(OUT / "training_bit_rates.json", dict(policy=policy.alphabet, rates=rates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "protocol", "collect", "fit", "select", "trace", "bit"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol()
    for name, fn in (("collect", collect), ("fit", fit), ("select", select), ("trace", check_trace), ("bit", check_bit)):
        if args.stage in ("all", name):
            fn()


if __name__ == "__main__":
    main()
