"""Record real test episodes of the frozen proposal study so the Three.js film can replay them tick by tick.

Each exported episode is re-run exactly as lunar.proposal_study ran it at test time: the same environment class
and keyword arguments (proposal_study.env_args), horizon, per-map action draw (derived.json draw_seed through
lunar.evaluate.uniforms_for), the whole 64-map chunk holding the chosen map, and the test's device (CPU for the
MLP arms and hand rules, cuda for F-cnn). Only the chosen lane is recorded. The relay hand rule, which the test
ran with the native run_heuristic, is stepped with the same native rule one tick at a time (env.heuristic(q)).
Every final metric is compared with the frozen test CSV row, and every plain trace is checked by
lunar.replay_check.verify. Frozen study files are only read.

Run from research/:
  python -m lunar.film_traces select     choose the maps and seeds -> results/proposal/film/selection.json
  python -m lunar.film_traces record     plain traces of the CPU episodes -> results/proposal/film/plain/
  .venv-cuda/Scripts/python.exe -m lunar.film_traces record --device cuda     the F-cnn episodes
  python -m lunar.film_traces film       film traces, index.json and TRACE_SCHEMA.md -> ../final-film/public/traces/
  python -m lunar.film_traces all        the four steps above (F-cnn through .venv-cuda)
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from math import isclose
import os
from pathlib import Path
import subprocess

import numpy as np

from . import proposal_study as ps
from .replay_check import DIRECTIONS, clear_segment, verify

ROOT = Path(__file__).resolve().parents[1]
FILM = Path("results/proposal/film")
PLAIN = FILM / "plain"
TRACES = ROOT.parent / "final-film" / "public" / "traces"
SCHEMA = "lunar-film-trace/1"
CHUNK = 64
GROUPS = {"std64": ["hand:relay64", "hand:best64", "F-full", "F-shared", "F-cnn"],
          "std32": ["hand:relay32", "S-full", "S-shared"]}
SEED_SETTING = {"F-full": "std64", "F-shared": "std64", "F-cnn": "std64", "F-lander": "std64",
                "S-full": "std32", "S-shared": "std32"}
MAP_RULE = ("Among the setting's test maps (256 std64, 256 std32), the map index m minimizing the sum over controllers c "
            "of ((x[c,m] - mean_c) / sd_c)^2, where x[c,m] is controller c's frozen test coverage_auc on map m (averaged "
            "over its 5 seeds for a learned arm) and mean_c, sd_c are the mean and population standard deviation over "
            "the maps. Controllers: std64 {hand:relay64, hand:best64, F-full, F-shared, F-cnn}; std32 {hand:relay32, "
            "S-full, S-shared}. Ties go to the lowest index.")
SEED_RULE = ("Each learned arm uses the seed whose mean test coverage_auc over its setting's maps (std64 for F arms, "
             "std32 for S arms) is closest to the arm's mean over its 5 seeds (ties go to the lower seed). F-full's "
             "std64 seed is reused in listen_nopeer and listen_blackout, which are exported only when the std64 map "
             "index is below 128 (those settings use std64 maps 0-127).")
REPRODUCTION = ("Each episode is the frozen test run itself, re-run as lunar.proposal_study ran it: same environment class "
                "and env_args, horizon 512, derived draw_seed via lunar.evaluate.uniforms_for, the whole 64-map chunk "
                "holding the map, the test's device (cpu; cuda for F-cnn); only that lane is recorded. test_row_match "
                "means all 13 recorded final metrics equal the study's episodes CSV row exactly.")


# ---------------------------------------------------------------------------------------------- selection
def episode(controller, setting, m, label, seed=None):
    hand = controller[5:] if controller.startswith("hand:") else None
    arm = None if hand else controller
    name = f"hand-{hand}" if hand else f"{arm}-{seed}"
    cuda = arm is not None and ps.plan()["arms"][arm]["trainer"] == "mapnet"
    return {"id": f"{setting}-m{m}-{name}", "controller": controller, "label": label, "seed": seed,
            "setting": setting, "suite": ps.plan()["settings"][setting]["suite"], "map": m, "name": name,
            "hand": hand, "arm": arm, "device": "cuda" if cuda else "cpu"}


def select():
    d = ps.derived()
    maps = {}
    for setting, group in GROUPS.items():
        x = np.stack([ps.table(setting, c, "coverage_auc").mean(0) for c in group])
        z = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        score = (z * z).sum(0)
        m = int(np.argmin(score))
        maps[setting] = {"map_index": m, "maps": int(x.shape[1]), "score": float(score[m]),
                         "median_score": float(np.median(score)),
                         "controllers": {c: {"coverage_auc": float(x[k, m]), "map_mean": float(x[k].mean()),
                                             "map_sd": float(x[k].std()), "z": float(z[k, m])}
                                         for k, c in enumerate(group)}}
    seeds = {}
    for arm, setting in SEED_SETTING.items():
        per = {s: float(ps.read(setting, f"{arm}-{s}", "coverage_auc").mean()) for s in d["seeds"][arm]}
        mean = float(np.mean(list(per.values())))
        seed = min(per, key=lambda s: (abs(per[s] - mean), s))
        seeds[arm] = {"setting": setting, "seed": seed, "seed_auc": per[seed], "arm_auc": mean,
                      "per_seed": {str(s): v for s, v in per.items()}}
    m64, m32 = maps["std64"]["map_index"], maps["std32"]["map_index"]
    sd = {arm: v["seed"] for arm, v in seeds.items()}
    eps = [episode("hand:relay64", "std64", m64, "Handwritten relay strategy"),
           episode("hand:best64", "std64", m64, "Best hand-written rule"),
           episode("F-full", "std64", m64, "Learned: per-rover credit", sd["F-full"]),
           episode("F-shared", "std64", m64, "Learned: shared team score", sd["F-shared"]),
           episode("F-cnn", "std64", m64, "Learned: CNN map reader", sd["F-cnn"]),
           episode("F-lander", "std64", m64, "Learned: lander-only radio", sd["F-lander"])]
    if m64 < ps.plan()["settings"]["listen_nopeer"]["maps"]:
        eps += [episode("F-full", "listen_nopeer", m64, "Learned: relays switched off", sd["F-full"]),
                episode("F-full", "listen_blackout", m64, "Learned: received maps hidden", sd["F-full"])]
    eps += [episode("hand:relay32", "std32", m32, "Handwritten relay strategy (32×32)"),
            episode("S-full", "std32", m32, "Learned: per-rover credit (32×32)", sd["S-full"]),
            episode("S-shared", "std32", m32, "Learned: shared team score (32×32)", sd["S-shared"])]
    out = {"map_rule": MAP_RULE, "seed_rule": SEED_RULE, "maps": maps, "seeds": seeds, "episodes": eps}
    FILM.mkdir(parents=True, exist_ok=True)
    (FILM / "selection.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for setting, v in maps.items():
        print(f"{setting}: map {v['map_index']} (score {v['score']:.3f}, median over maps {v['median_score']:.3f})")
    for arm, v in seeds.items():
        print(f"{arm}: seed {v['seed']} ({v['setting']} coverage_auc {v['seed_auc']:.4f} vs arm mean {v['arm_auc']:.4f})")
    return out


def selection():
    return json.loads((FILM / "selection.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- recording
def check_stamp(ep):
    """The stored test CSV must have been made from exactly these inputs (lunar.proposal_study.evaluate_job)."""
    p, d = ps.plan(), ps.derived()
    s = p["settings"][ep["setting"]]
    stamp = {"draw_seed": d["draw_seed"], "maps_sha256": ps.sha_norm(ps.OUT / "maps" / f"{s['suite']}.npz"),
             "setting": s, "env": ps.env_args(ep["setting"], ep["arm"])}
    if ep["arm"]:
        stamp["checkpoint_sha256"] = ps.sha_norm(ps.run_dir(ep["arm"], ep["seed"]) / "best.pt")
    else:
        stamp["hand"] = p["hands"][ep["hand"]]
    stored = json.loads(ps.episode_path(ep["setting"], ep["name"]).with_suffix(".json").read_text())
    if stored != stamp:
        raise ValueError(f"{ep['id']}: the stored test CSV was made from other inputs")


def test_row(ep):
    with ps.episode_path(ep["setting"], ep["name"]).open(newline="") as f:
        rows = list(csv.DictReader(f))
    row = rows[ep["map"]]
    if int(row["map"]) != ep["map"]:
        raise ValueError(f"{ep['id']}: CSV row order")
    return {"map": ep["map"], **{k: float(row[k]) for k in ps.METRICS}}


def run_episode(ep):
    from .evaluate import uniforms_for
    p, d = ps.plan(), ps.derived()
    setting, m = ep["setting"], ep["map"]
    _, maps, pool = ps.setting_maps(setting)
    horizon, draw = p["horizon"], d["draw_seed"]
    kw = ps.env_args(setting, ep["arm"])
    check_stamp(ep)
    start = m // CHUNK * CHUNK
    chunk = maps[start:start + CHUNK]
    lane = m - start
    ckpt = None
    if ep["hand"]:
        h = p["hands"][ep["hand"]]
        if h["kind"] == "relay":
            from .env import BatchEnv
            env, q = BatchEnv(len(chunk), horizon=horizon, **kw), int(h["q"])

            def act(t):
                return env.heuristic(q)
        else:
            from .env_coord import CoordBatchEnv
            from .hand_coord import params
            prm = params(json.loads(Path(h["spec"]).read_text())["winner"])
            env = CoordBatchEnv(len(chunk), horizon=horizon, **kw)

            def act(t):
                return env.coord(prm)
    else:
        trainer = p["arms"][ep["arm"]]["trainer"]
        ckpt = ps.run_dir(ep["arm"], ep["seed"]) / "best.pt"
        draws = uniforms_for(draw, range(start, start + len(chunk)), horizon, kw["team_size"])
        if trainer == "proposal_train":
            from .advised import AdvisedEnv, load
            policy = load(ckpt)[0]
            env = AdvisedEnv(len(chunk), horizon=horizon, **kw)
        elif trainer == "mapnet":
            from .mapnet import MapAdvisedEnv, load
            policy = load(ckpt, ep["device"])[0]
            env = MapAdvisedEnv(len(chunk), coord=None, horizon=horizon, **kw)
        else:
            raise NotImplementedError(f"trainer {trainer}")

        def act(t):
            local, mask = env.local()
            return policy.act(local, mask, uniforms=draws[t])
    frames = []
    with env:
        env.reset(chunk)
        for t in range(horizon):
            actions = act(t)
            state = env.state()
            if int(state["t"][lane]) != t:
                raise RuntimeError(f"{ep['id']}: lane clock {int(state['t'][lane])} at step {t}")
            reward, done = env.step(actions)
            after = env.metrics()
            frames.append({"t": t + 1, "pos": state["pos"][lane].tolist(), "heading": state["heading"][lane].tolist(),
                           "actions": actions[lane].tolist(), "coverage": float(after["coverage"][lane]),
                           "relay_cells": int(after["relay_cells"][lane]), "sends": int(after["sends"][lane]),
                           "team_reward": float(reward[lane, 0, 0])})
            if done[lane]:
                break
        end, final = env.state(), env.metrics()
    return {"pool": Path(pool).name, "map": m, "terrain": maps[m].tolist(), "horizon": horizon, "draw_seed": draw,
            "checkpoint": ckpt.as_posix() if ckpt else None, "peer": kw["peer"], "auto_send": kw["auto_send"],
            "radio_range": 0, "end_pos": end["pos"][lane].tolist(), "end_heading": end["heading"][lane].tolist(),
            "final_metrics": {k: float(v[lane]) for k, v in final.items()}, "frames": frames}


def record(device="cpu", only=None):
    import torch
    torch.set_num_threads(1)  # as lunar.proposal_study.evaluate_job
    ps.verify()
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda is unavailable in this interpreter; use .venv-cuda/Scripts/python.exe")
    PLAIN.mkdir(parents=True, exist_ok=True)
    for ep in selection()["episodes"]:
        if ep["device"] != device or (only and ep["id"] not in only):
            continue
        trace = run_episode(ep)
        (PLAIN / f"{ep['id']}.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n")
        row = test_row(ep)
        differ = [k for k in ps.METRICS if trace["final_metrics"][k] != row[k]]
        try:
            verify(trace)
            checked = "replay_check passed"
        except ValueError as exc:
            checked = f"replay_check FAILED: {exc}"
        print(f"{ep['id']}: {len(trace['frames'])} steps, "
              f"{'matches the test row' if not differ else 'DIFFERS from the test row on ' + ', '.join(differ)}; {checked}",
              flush=True)


# ---------------------------------------------------------------------------------------------- film traces
def replay(trace, check_reward=True):
    """lunar.replay_check.verify's loop with the same checks, also recording what happened in each tick."""
    grid = trace["terrain"]
    side = len(grid)
    if not side or any(len(row) != side for row in grid):
        raise ValueError("trace requires a square grid")
    board = {(x, y): value for y, row in enumerate(grid) for x, value in enumerate(row)}
    hazards = {p for p, tile in board.items() if tile == 1}
    pois = {p for p, tile in board.items() if tile == 2}
    lander, = [p for p, tile in board.items() if tile == 3]
    frames = trace["frames"]
    if not frames:
        raise ValueError("empty episode")
    horizon = trace["horizon"]
    n = len(frames[0]["actions"])
    if n not in (2, 3, 4, 5) or not 1 <= len(frames) <= horizon:
        raise ValueError("invalid team size or trace duration")
    start_offsets = ((0, -1), (0, 1), (1, 0), (-1, 0), (1, -1))
    positions = [(lander[0] + dx, lander[1] + dy) for dx, dy in start_offsets[:n]]
    headings = [0, 2, 1, 3, 1][:n]
    start = {"pos": [list(p) for p in positions], "heading": list(headings)}
    common = {lander, *positions}
    targets = board.keys() - hazards - common
    pois &= targets
    seen = [set() for _ in positions]
    known = [set(common) for _ in positions]
    delivered = set(common)
    number_sends = useful_sends = failed = attempts = relayed = poi_arrivals = 0
    coverage_sum = 0
    peer = trace.get("peer", True)
    automatic = trace.get("auto_send", False)
    radio_range = trace.get("radio_range", 0)

    @lru_cache(maxsize=None)
    def los(a, b):
        return clear_segment(a, b, hazards)

    def linked(a, b):
        dist_sq = (a[0] - b[0])**2 + (a[1] - b[1])**2
        return (not radio_range or dist_sq <= radio_range**2) and los(a, b)

    def cells(group):
        return sorted(y * side + x for x, y in group)

    def sense():
        fresh = []
        for i, ((x, y), heading) in enumerate(zip(positions, headings)):
            forward_x, forward_y = DIRECTIONS[heading]
            new = set()
            for f in range(5):
                for l in range(-f, f + 1):
                    cell = x + f*forward_x - l*forward_y, y + f*forward_y + l*forward_x
                    if cell in board and los((x, y), cell) and cell not in seen[i]:
                        new.add(cell)
            seen[i] |= new
            known[i].update(seen[i])
            fresh.append(cells(new))
        return fresh

    def check(actual, expected, name, t):
        if isinstance(actual, float):
            equal = isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-7)
        else:
            equal = actual == expected
        if not equal:
            raise ValueError(f"step {t} {name}: replay {actual}, recorded {expected}")

    def indices():
        return [y * side + x for x, y in positions]

    initial_seen = sense()
    out = []
    for t, frame in enumerate(frames, 1):
        check(t, frame["t"], "clock", t)
        check(indices(), frame["pos"], "starting positions", t)
        check(headings, frame["heading"], "starting headings", t)
        actions = frame["actions"]
        if len(actions) != n or any(a not in (0, 1, 2, 3) for a in actions):
            raise ValueError(f"invalid joint action at step {t}")
        before = {"pos": [list(p) for p in positions], "heading": list(headings)}
        links = {"lander": [linked(p, lander) for p in positions],
                 "peers": [[i, j] for i in range(n) for j in range(i + 1, n)
                           if peer and linked(positions[i], positions[j])]}
        packets = [set() for _ in positions]
        upload = set()
        upload_seen_directly = set()
        sends = []
        for i, (p, a) in enumerate(zip(positions, actions)):
            if a != 3 and not automatic:
                continue
            useful = False
            number_sends += 1
            to_lander = linked(p, lander)
            if to_lander:
                useful = bool((known[i] - delivered) & targets)
                upload.update(known[i])
                upload_seen_directly.update(seen[i])
            to = []
            for j, receiver in enumerate(positions):
                if peer and j != i and linked(p, receiver):
                    useful |= bool((known[i] - known[j]) & targets)
                    packets[j].update(known[i])
                    to.append(j)
            useful_sends += useful
            sends.append({"from": i, "to_lander": to_lander, "to": to, "useful": useful})
        received = []
        for i, packet in enumerate(packets):
            received.append(cells(packet - known[i]))
            known[i].update(packet)
        fresh = (upload - delivered) & targets
        delivered.update(upload)
        relay_only = fresh - upload_seen_directly
        relayed += len(relay_only)
        fresh_pois = len(fresh & pois)
        poi_arrivals += fresh_pois * t
        reached = len(delivered & targets)
        complete = reached == len(targets)
        coverage = reached / len(targets)
        coverage_sum += coverage
        reward = (1 + .05 * (1 - t / horizon)) * len(fresh) + 5 * fresh_pois
        if complete:
            reward += .1 * len(targets)
        check(coverage, frame["coverage"], "delivered coverage", t)
        check(relayed, frame["relay_cells"], "relay-only deliveries", t)
        check(number_sends, frame["sends"], "broadcast attempts", t)
        if check_reward:
            check(reward, frame["team_reward"], "shared reward", t)

        destinations = []
        for (x, y), h, a in zip(positions, headings, actions):
            dx, dy = DIRECTIONS[h]
            dest = x + dx, y + dy
            legal = a == 2 and dest in board and dest not in hazards and dest not in positions and dest != lander
            destinations.append(dest if legal else None)
        reservations = Counter(destinations)
        moved = [False] * n
        for i, (a, dest) in enumerate(zip(actions, destinations)):
            if a == 2:
                attempts += 1
                if dest is None or reservations[dest] != 1:
                    failed += 1
                else:
                    positions[i] = dest
                    moved[i] = True
            elif a in (0, 1):
                headings[i] = (headings[i] + 2*a - 1) % 4
        newly_seen = sense()
        if complete and t != len(frames):
            raise ValueError("trace contains actions after mission completion")
        out.append({"t": t, **before, "actions": list(actions), "links": links, "sends": sends, "received": received,
                    "delivered": cells(fresh), "relayed": cells(relay_only), "moved": moved, "seen": newly_seen,
                    "coverage": coverage, "relay_cells": relayed, "sends_total": number_sends})
    if not complete and t != horizon:
        raise ValueError("trace ends before the episode limit without completion")
    check(indices(), trace["end_pos"], "final positions", t)
    if "end_heading" in trace:
        check(headings, trace["end_heading"], "final headings", t)
    frequencies = Counter(p for view in seen for p in view & targets)
    delivered_pois = len(pois & delivered)
    result = {
        "coverage_auc": (coverage_sum + (horizon - t)*int(complete)) / horizon,
        "coverage": coverage, "complete": int(complete), "steps": t,
        "poi_time": (poi_arrivals + horizon*(len(pois) - delivered_pois)) / len(pois) if pois else 0.,
        "overlap": sum(c >= 2 for c in frequencies.values()) / len(frequencies) if frequencies else 0.,
        "useful_send_fraction": useful_sends / number_sends if number_sends else 0.,
        "seen": len(frequencies) / len(targets), "relay_cells": relayed, "sends": number_sends,
        "failed_forward": failed, "attempted_forward": attempts,
        "poi_coverage": delivered_pois / len(pois) if pois else 0.,
    }
    for name, expected in trace.get("final_metrics", {}).items():
        check(result[name], expected, name, t)
    if sum(len(f["delivered"]) for f in out) != reached or sum(len(f["relayed"]) for f in out) != relayed:
        raise ValueError("delivery deltas do not add up")
    events = {"lander": list(lander), "targets": len(targets), "start": start, "initial_seen": initial_seen,
              "frames": out, "end": {"pos": [list(p) for p in positions], "heading": list(headings)}}
    return events, result


SCHEMA_MD = """# lunar-film-trace/1

One real test episode of the frozen proposal study (`research/results/proposal/study`), re-run exactly as it was
tested and replayed tick by tick by `research/lunar/film_traces.py`. `index.json` lists the traces, the map and
seed selection rules and the study provenance (`traces[]`: id, file, controller, label, seed, setting, map_index,
side, team, metrics, test_row_match).

- Grid: `terrain[y][x]` is 0 free, 1 hazard, 2 POI, 3 lander; `y` grows downward. Positions are `[x, y]`; a cell
  is the index `y*side + x`. Heading `h` faces `directions[h]` = `[dx, dy]` (0 north/up, 1 east, 2 south, 3 west).
  Actions: 0 turn left, 1 turn right, 2 forward, 3 send.
- Top level: schema, id, controller, label, seed (null for hand rules), setting, suite, map_index, map_sha256
  (SHA-256 of the map's uint8 bytes), side, horizon, team, peer (rover-to-rover radio on), auto_send, blackout
  (received maps hidden from the actor; radio unchanged), terrain, lander, targets (cells counted by coverage),
  start {pos, heading}, initial_seen[r] (cells rover r sees at t = 0), directions, end {pos, heading}, metrics
  (the 13 replayed metrics), test_row (the study's CSV row), test_row_match (all recorded final metrics equal it
  exactly), frames.
- `frames[k]` is tick t = k + 1: pos and heading before acting; actions; links {lander[r], peers [[i, j]]} at the
  start of the tick; sends [{from, to_lander, to (rover indices), useful (carried a target cell the lander or a
  receiving rover lacked)}]; received[r] (cells newly added to rover r's map from packets); delivered (target cells
  newly reaching the lander); relayed (delivered cells that no uploading rover saw itself); moved[r] (forward
  succeeded); seen[r] (cells newly seen after moving); coverage, relay_cells and sends_total after the tick.
- Cell lists are deltas. Rover r's map is the lander and start cells plus initial_seen[r] and every earlier
  seen[r] and received[r] (hazards included); coverage is the running count of delivered cells / targets.
- Within a tick: every send carries the sender's map as it was at the start of the tick and is merged at the end
  of the send phase (one hop per tick); then rovers turn or move (no move into a hazard, the lander or a cell
  occupied at the start of the tick; two rovers claiming one cell both stay); then each rover senses. The episode
  ends at full coverage or at the horizon.
"""


def film():
    sel = selection()
    p, d = ps.plan(), ps.derived()
    TRACES.mkdir(parents=True, exist_ok=True)
    entries, table = [], []
    for ep in sel["episodes"]:
        plain = json.loads((PLAIN / f"{ep['id']}.json").read_text())
        try:
            verify(plain)
            checked, reward_checked = True, True
        except ValueError as exc:
            print(f"{ep['id']}: replay_check failed: {exc}")
            checked, reward_checked = False, "shared reward" not in str(exc)
        try:
            events, metrics = replay(plain, check_reward=reward_checked)
        except ValueError as exc:
            print(f"{ep['id']}: NOT EXPORTED, the trace does not replay: {exc}")
            table.append((ep, None, False, checked))
            continue
        grid = ps.setting_maps(ep["setting"])[1][ep["map"]]
        if grid.tolist() != plain["terrain"]:
            raise ValueError(f"{ep['id']}: terrain differs from the study map")
        row = test_row(ep)
        match = all(plain["final_metrics"][k] == row[k] for k in ps.METRICS)
        kw = ps.env_args(ep["setting"], ep["arm"])
        trace = {"schema": SCHEMA, "id": ep["id"], "controller": ep["controller"], "label": ep["label"],
                 "seed": ep["seed"], "setting": ep["setting"], "suite": ep["suite"], "map_index": ep["map"],
                 "map_sha256": hashlib.sha256(np.ascontiguousarray(grid).tobytes()).hexdigest(), "side": len(grid),
                 "horizon": plain["horizon"], "team": len(plain["frames"][0]["actions"]), "peer": plain["peer"],
                 "auto_send": plain["auto_send"], "blackout": kw["blackout"], "terrain": plain["terrain"],
                 "lander": events["lander"], "targets": events["targets"], "start": events["start"],
                 "initial_seen": events["initial_seen"], "directions": [list(v) for v in DIRECTIONS],
                 "end": events["end"], "metrics": metrics, "test_row": row, "test_row_match": match,
                 "frames": events["frames"]}
        (TRACES / f"{ep['id']}.json").write_text(json.dumps(trace, separators=(",", ":"), ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
        entries.append({"id": ep["id"], "file": f"{ep['id']}.json", "controller": ep["controller"], "label": ep["label"],
                        "seed": ep["seed"], "setting": ep["setting"], "map_index": ep["map"], "side": len(grid),
                        "team": trace["team"],
                        "metrics": {k: metrics[k] for k in ("coverage_auc", "coverage", "complete", "steps",
                                                            "relay_cells", "sends", "useful_send_fraction")},
                        "test_row_match": match})
        table.append((ep, metrics, match, checked if reward_checked else "team_reward FAILED, rest passed"))
    index = {"schema": SCHEMA,
             "study": {"path": "research/results/proposal/study", "commit": d["commit"], "draw_seed": d["draw_seed"],
                       "horizon": p["horizon"], "protocol_sha256": ps.sha_norm(ps.OUT / "protocol.json")},
             "reproduction": REPRODUCTION,
             "selection": {"map_rule": sel["map_rule"], "seed_rule": sel["seed_rule"], "maps": sel["maps"],
                           "seeds": sel["seeds"]},
             "traces": entries}
    (TRACES / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (TRACES / "TRACE_SCHEMA.md").write_text(SCHEMA_MD, encoding="utf-8")
    print(f"\n{'id':38} {'controller':13} {'seed':>8} {'map':>4} {'auc':>7} {'cover':>7} {'done':>4} {'steps':>5} "
          f"{'row match':>9}  replay_check")
    for ep, m, match, checked in table:
        if m is None:
            print(f"{ep['id']:38} {ep['controller']:13} {str(ep['seed'] or '-'):>8} {ep['map']:>4}  not exported")
            continue
        print(f"{ep['id']:38} {ep['controller']:13} {str(ep['seed'] or '-'):>8} {ep['map']:>4} {m['coverage_auc']:7.4f} "
              f"{m['coverage']:7.4f} {m['complete']:>4} {m['steps']:>5} {str(match):>9}  "
              f"{'passed' if checked is True else checked or 'FAILED'}")
    sizes = sorted((f.name, f.stat().st_size) for f in TRACES.glob("*.json"))
    print(f"\n{len(sizes)} files in {TRACES}, {sum(s for _, s in sizes) / 1e6:.2f} MB "
          f"(largest {max(s for _, s in sizes) / 1e3:.0f} kB)")


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("select")
    rec = sub.add_parser("record")
    rec.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    rec.add_argument("--only", nargs="+", help="episode ids")
    sub.add_parser("film")
    sub.add_parser("all")
    a = ap.parse_args()
    if a.action == "select":
        return select()
    if a.action == "record":
        return record(a.device, a.only)
    if a.action == "film":
        return film()
    sel = select()
    record("cpu")
    if any(ep["device"] == "cuda" for ep in sel["episodes"]):
        subprocess.run([str(ROOT / ps.GPU_PY), "-m", "lunar.film_traces", "record", "--device", "cuda"], check=True)
    film()


if __name__ == "__main__":
    main()
