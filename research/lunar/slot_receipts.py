"""Replay prespecified raw missions against the action simulator and a geometric oracle."""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import io
import json
from math import isclose
from pathlib import Path

import numpy as np
import torch

from .decision_experiment import file_sha
from .env import BatchEnv, METRICS
from .evaluate import uniforms_for
from .maps import digest
from .replay_check import clear_segment, DIRECTIONS
from .slot_env import SlotEnv, verify_slot_trace
from .slot_maps import DRAWS
from .slot_mission import motor_commands, navigator, slot_inputs
from .slot_study import Arm, pool, radio, ROOT

RECEIPTS = ROOT / "receipts"
MAPS = (0, 1)
HORIZON = 512
COHORTS = ("radio", "motion", "bandwidth")


def arms(cohort):
    draw = DRAWS[cohort][0]
    if cohort == "motion":
        policies = (("trained", "hand"), ("trained", "transfer"),
                    ("hybrid", "hand"), ("fixed_mix", "hand"))
        return [Arm(cohort, m, r, 0, 101, 8, draw) for m,r in policies]
    periods = (8,) if cohort == "radio" else (4, 16)
    return [Arm(cohort, "trained", r, 0, 101, p, draw)
            for r in ("hand", "transfer", "fork") for p in periods]


@lru_cache(maxsize=3)
def sealed(cohort):
    path = ROOT/"seals"/f"{cohort}.json"
    record = json.loads(path.read_text())
    if record["cohort"] != cohort:
        raise ValueError("Wrong cohort seal")
    for name, expected in record["inputs"].items():
        if file_sha(Path(name)) != expected:
            raise ValueError(f"Frozen {cohort} dependency differs: {name}")
    return frozenset(record["arms"]), file_sha(path)


def source(arm):
    groups, seal_sha = sealed(arm.cohort)
    if arm.relative.as_posix() not in groups:
        raise ValueError("This policy arm was not registered")
    path = ROOT/"episodes"/arm.relative
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["map"]) in MAPS]
    if len(rows) != len(MAPS) or sorted(int(r["map"]) for r in rows) != list(MAPS):
        raise ValueError(f"Missing or duplicate prespecified maps in {path}")
    return path, seal_sha, {int(row["map"]):row for row in rows}


def check_equal(actual, expected, label):
    if isinstance(actual, (float, np.floating)):
        match = isclose(float(actual), float(expected), rel_tol=2.e-12, abs_tol=2.e-12)
    else:
        match = actual == expected
    if not match:
        raise ValueError(f"{label}: {actual} disagrees with {expected}")


def motors(model, arm, env, local, mask, u):
    if hasattr(model, "motor"):
        return model.motor(env, local, mask, u)
    return motor_commands(arm.movement, model, local, mask, u)


def capture(arm, mid, grid):
    model = navigator(arm.nav, arm.movement)
    policy = radio(arm.radio, arm.fit)
    draws = uniforms_for(arm.draw, [mid], HORIZON, 3)
    frames = []
    history = np.zeros((16, 1, 3), dtype=np.int16)
    last = np.zeros((1,3), dtype=np.int32)
    with SlotEnv(1, horizon=HORIZON, period=arm.period) as env:
        env.reset(grid[None])
        for t, u in enumerate(draws):
            local, mask = env.local()
            history[t%16] = local[...,81] > .5
            state = env.state()
            motor = motors(model, arm, env, local, mask, u)
            grant, bit, private = 0, None, None
            if (t+1)%arm.period == 0:
                info = env.slot()
                ids = [int(info[k][0]) for k in ("requester","holder")]
                x = slot_inputs(info, local, history.sum(0)/min(16,t+1), last, t, HORIZON)
                ctx = np.array([int(t >= HORIZON/2)])
                bit = int(policy.encode(ctx, x[:,ids[0]])[0])
                grant = int(policy.grant(ctx, x[:,ids[1]], np.array([bit]))[0])
                private = x[0,ids].tolist()
            reward, done = env.step(motor, grant)
            audit, m = env.audit(), env.metrics()
            sender = int(audit["last_sender"][0])
            if sender >= 0:
                last[0,sender] = t+1
            frame = dict(t=t+1, pos=state["pos"][0].tolist(), heading=state["heading"][0].tolist(),
                         motors=motor[0].tolist(), bit=bit, grant=grant, actions=audit["last_actions"][0].tolist(),
                         team_reward=float(reward[0,0,0]), coverage=float(m["coverage"][0]),
                         relay_cells=int(m["relay_cells"][0]), sends=int(m["sends"][0]))
            if private is not None:
                frame["private"] = private
            frames.append(frame)
            if done[0]:
                break
    return dict(schema=1, arm=asdict(arm), map=mid, terrain=grid.tolist(), terrain_sha256=digest(grid),
                period=arm.period, horizon=HORIZON, radio_range=0, frames=frames,
                end_pos=audit["pos"][0].tolist(), end_heading=audit["heading"][0].tolist(),
                final_metrics={k:float(v[0]) for k,v in m.items()})


class SensedMaps:
    """Rebuild each private map, individual lander ACKs and recent contacts from geometry."""
    def __init__(self, trace):
        g = np.asarray(trace["terrain"])
        self.side = len(g)
        self.lander, = [(int(x),int(y)) for y,x in np.argwhere(g == 3)]
        hazards = {(int(x),int(y)) for y,x in np.argwhere(g == 1)}
        self.los = lru_cache(None)(lambda a,b: clear_segment(a,b,hazards))
        common = {self.lander, *self.positions(trace["frames"][0])}
        self.targets = {(int(x),int(y)) for y,x in np.argwhere(g != 1)} - common
        self.pois = {(int(x),int(y)) for y,x in np.argwhere(g == 2)} & self.targets
        self.known = [set(common) for _ in range(3)]
        self.acked = [set(common) for _ in range(3)]
        self.lander_map = set(common)
        self.direct_history = np.zeros((16,3), np.int8)
        self.last_send = [0]*3

    def positions(self, frame):
        return [(p%self.side, p//self.side) for p in frame["pos"]]

    def sense(self, frame):
        pos = self.positions(frame)
        direct = [self.los(p, self.lander) for p in pos]
        links = [[i != j and self.los(p,q) for j,q in enumerate(pos)] for i,p in enumerate(pos)]
        t = frame["t"] - 1
        self.direct_history[t%16] = direct
        for i, ((x,y), h) in enumerate(zip(pos, frame["heading"])):
            dx,dy = DIRECTIONS[h]
            for f in range(5):
                for lateral in range(-f,f+1):
                    q = x+f*dx-lateral*dy, y+f*dy+lateral*dx
                    if (0 <= q[0] < self.side and 0 <= q[1] < self.side
                            and self.los(pos[i], q)):
                        self.known[i].add(q)
        return direct, links

    def private(self, i, t, direct, links):
        pending = (self.known[i] - self.acked[i]) & self.targets
        return [len(pending), len(pending & self.pois), int(direct[i]), int(any(links[i])),
                self.direct_history[:,i].sum()/min(t+1,16), t-self.last_send[i],
                t/HORIZON, len(self.known[i])/(self.side**2)]

    def send(self, i, tick, direct, links):
        if direct[i]:
            self.lander_map.update(self.known[i])
            self.acked[i].update(self.known[i])
        for j,linked in enumerate(links[i]):
            if linked:
                self.known[j].update(self.known[i])
        self.last_send[i] = tick


def reenact(arm, trace):
    # The original environment knows nothing about the exclusive-slot wrapper.
    # It consumes the recorded primitive actions while reproducing policy proposals.
    model = navigator(arm.nav, arm.movement)
    arbiter = radio(arm.radio, arm.fit)
    sensed = SensedMaps(trace)
    grid = np.asarray(trace["terrain"], dtype=np.uint8)
    draws = uniforms_for(arm.draw, [trace["map"]], HORIZON, 3)
    contested = empty = bit_one = requester_wins = 0
    with BatchEnv(1,horizon=HORIZON) as env:
        env.reset(grid[None])
        for t, frame in enumerate(trace["frames"]):
            local, mask = env.local()
            motor = motors(model, arm, env, local, mask, draws[t])
            check_equal(motor[0].tolist(), frame["motors"], f"tick {t+1} reproduced motor")
            direct, links = sensed.sense(frame)
            if (t+1)%arm.period == 0:
                slot = (t+1)//arm.period-1
                pair = (slot%3, (slot+1)%3)
                if slot//3%2:
                    pair = pair[::-1]
                x = np.asarray([sensed.private(i,t,direct,links) for i in pair])
                np.testing.assert_array_equal(x, frame["private"], err_msg=f"tick {t+1}: reconstructed private data")
                context = np.array([int(t >= HORIZON/2)])
                bit = int(arbiter.encode(context, x[:1])[0])
                grant = int(arbiter.grant(context, x[1:], np.array([bit]))[0])
                check_equal((bit,grant), (frame["bit"],frame["grant"]), f"tick {t+1} reproduced decisions")
                eligible = [direct[i] or any(links[i]) for i in pair]
                if all(eligible):
                    contested += 1
                    bit_one += bit
                    requester_wins += grant
                empty += int(not any(eligible))
            elif frame["bit"] is not None or frame["grant"] != 0 or "private" in frame:
                raise ValueError("Control packet outside a transmission slot")
            actions = np.array([frame["actions"]])
            for i in np.flatnonzero(actions[0] == 3):
                sensed.send(i, t+1, direct, links)
            rew, done = env.step(actions)
            check_equal(float(rew[0,0,0]), frame["team_reward"], f"tick {t+1} original reward")
            check_equal(bool(done[0]), t+1 == len(trace["frames"]), f"tick {t+1} original termination")
        original = {k:float(v[0]) for k,v in env.metrics().items()}
    sensed.los.cache_clear()
    target, pois = len(sensed.targets), len(sensed.pois)
    cells, points = len(sensed.lander_map & sensed.targets), len(sensed.lander_map & sensed.pois)
    return dict(map=trace["map"], map_hash=digest(grid), draw=arm.draw, unique_cells=cells,
                unique_pois=points, target=target,total_pois=pois, objective=.5*(cells/target+points/pois),
                contested=contested, requester_wins=requester_wins, bit_one=bit_one, empty_slots=empty,
                **original)


def audit(arm, trace, row, mid, grid):
    check_equal(trace["arm"], asdict(arm), "controller identity")
    check_equal((trace["map"],trace["period"],trace["horizon"],trace["radio_range"]),
                (mid,arm.period,HORIZON,0), "trace configuration")
    h = digest(grid)
    check_equal(h, trace["terrain_sha256"], "recorded terrain")
    check_equal(h, digest(np.asarray(trace["terrain"],np.uint8)), "raw terrain")
    oracle = verify_slot_trace(trace)
    replay = reenact(arm, trace)
    check_equal(set(replay), set(row), "release fields")
    for key, actual in replay.items():
        if key == "map_hash":
            expected = row[key]
        else:
            expected = float(row[key]) if isinstance(actual,float) else int(row[key])
        check_equal(actual, expected, f"CSV field {key}")
    for key in METRICS:
        check_equal(float(oracle[key]), replay[key], f"independent metric {key}")
    check_equal(oracle["contested"], replay["contested"], "contested")
    check_equal(oracle["empty"], replay["empty_slots"], "empty")
    check_equal(sum(oracle["granted"]), int(replay["sends"]), "granted")
    raw_row = json.dumps(row,sort_keys=True,separators=(",",":")).encode()
    return dict(map=mid, terrain_sha256=h, csv_row_sha256=hashlib.sha256(raw_row).hexdigest(),
                checked_fields=len(row), reconstructed_private_slots=oracle["slots"], raw=replay,
                independent_slots={k:oracle[k] for k in ("slots","single","empty","contested","granted")})


def trace_path(arm, mid):
    return RECEIPTS/arm.cohort/f"{arm.movement}_{arm.radio}_p{arm.period}_m{mid}.json.gz"


def pack(trace):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="",mode="wb",fileobj=buffer,mtime=0) as stream:
        stream.write(json.dumps(trace,separators=(",",":"),allow_nan=False).encode())
    return buffer.getvalue()


def receipt(cohort, write=False):
    checks = []
    torch.set_num_threads(1)
    for arm in arms(cohort):
        csv_path, seal_sha, rows = source(arm)
        grids = pool(cohort)
        csv_sha = file_sha(csv_path)
        for mid in MAPS:
            path = trace_path(arm, mid)
            if path.exists():
                trace = json.loads(gzip.decompress(path.read_bytes()))
            elif write:
                trace = capture(arm, mid, grids[mid])
            else:
                raise FileNotFoundError(path)
            result = audit(arm,trace,rows[mid],mid,grids[mid])
            if write and not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(pack(trace))
                tmp.replace(path)
            checks.append(dict(arm=asdict(arm), trace=path.as_posix(),trace_sha256=file_sha(path),
                               raw_file=csv_path.as_posix(), raw_file_sha256=csv_sha, **result))
    files = (Path(__file__),Path("lunar/replay_check.py"),Path("lunar/slot_env.py"),
             Path("native/bridge.cpp"),Path("native/sim.hpp"),Path("native/features.hpp"))
    record = dict(cohort=cohort,cohort_seal_sha256=seal_sha, navigators=[101], maps=list(MAPS),
                  draw=DRAWS[cohort][0], source_hashes={p.name:file_sha(p) for p in files},
                  verified_episodes=len(checks), episodes=checks)
    index = RECEIPTS/f"{cohort}.json"
    if index.exists():
        check_equal(json.loads(index.read_text()), record, f"{cohort} receipt")
    elif write:
        index.write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())
    else:
        raise FileNotFoundError(index)
    return len(checks)


def verify():
    return {cohort:receipt(cohort) for cohort in COHORTS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("write","verify"))
    parser.add_argument("cohort",nargs="?",choices=COHORTS)
    args = parser.parse_args()
    for cohort in ([args.cohort] if args.cohort else COHORTS):
        print(cohort, receipt(cohort,write=args.action=="write"), "verified physical episodes",flush=True)
