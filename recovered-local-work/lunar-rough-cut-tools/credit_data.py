"""Data for the film's credit charts, from one real test mission.

Re-runs the replayed F-full test mission on map 233 exactly as lunar.film_traces does (same env class and arguments,
chunk, lane and action draw) and records every rover's four reward parts each tick from the environment itself:
team (shared), difference (deletion credit), shaping (discovery bonus) and flat. From the replay trace it also takes,
per cell, who saw it first and when, when each rover first knew it, and when it reached the lander, so the charts can
draw the map and each rover's discovery-bonus potential at any tick.

Reads the frozen study (run with cwd = research/); writes final-film/src/credit-data.json in the rough-cut copy.
"""
import json
import sys
from pathlib import Path

RESEARCH = Path(r"C:\Users\afaqv\Carleton\COMP5801\lunar-fair-retest\research")
sys.path.insert(0, str(RESEARCH))
import numpy as np  # noqa: E402

from lunar import film_traces as ft, proposal_study as ps  # noqa: E402

EPISODE = "std64-m233-F-full-4774786"
TRACE = RESEARCH.parent / "final-film" / "public" / "traces" / f"{EPISODE}.json"
OUT = Path(r"C:\Users\afaqv\Carleton\COMP5801\lunar-rough-cut\final-film\src\credit-data.json")
GAMMA = 0.99


def rewards(ep):
    """film_traces.run_episode for a learned MLP arm, keeping reward[lane] (rovers x 4 parts) for every tick."""
    from lunar.advised import AdvisedEnv, load
    from lunar.evaluate import uniforms_for
    p, d = ps.plan(), ps.derived()
    setting, m = ep["setting"], ep["map"]
    _, maps, _ = ps.setting_maps(setting)
    horizon, kw = p["horizon"], ps.env_args(setting, ep["arm"])
    ft.check_stamp(ep)
    start = m // ft.CHUNK * ft.CHUNK
    chunk, lane = maps[start:start + ft.CHUNK], m - start
    assert p["arms"][ep["arm"]]["trainer"] == "proposal_train"
    policy = load(ps.run_dir(ep["arm"], ep["seed"]) / "best.pt")[0]
    draws = uniforms_for(d["draw_seed"], range(start, start + len(chunk)), horizon, kw["team_size"])
    env = AdvisedEnv(len(chunk), horizon=horizon, **kw)
    out, coverage = [], []
    with env:
        env.reset(chunk)
        for t in range(horizon):
            local, mask = env.local()
            reward, done = env.step(policy.act(local, mask, uniforms=draws[t]))
            out.append(reward[lane].astype(float).tolist())
            coverage.append(float(env.metrics()["coverage"][lane]))
            if done[lane]:
                break
    return np.array(out), coverage  # (ticks, rovers, [team, difference, shaping, flat])


def main():
    ep = next(e for e in ft.selection()["episodes"] if e["id"] == EPISODE)
    parts, coverage = rewards(ep)
    tr = json.loads(TRACE.read_text(encoding="utf-8"))
    side, team, frames = tr["side"], tr["team"], tr["frames"]
    if len(frames) != len(parts) or any(abs(a - f["coverage"]) > 1e-9 for a, f in zip(coverage, frames)):
        raise SystemExit("the re-run does not match the replay trace")
    terrain = np.array(tr["terrain"]).reshape(-1)
    never = 10 ** 6
    # Lander and start cells are on every map from the start (TRACE_SCHEMA) and are not targets.
    common = {tr["lander"][1] * side + tr["lander"][0]} | {y * side + x for x, y in tr["start"]["pos"]}
    targets = terrain != 1
    targets[list(common)] = False
    assert int(targets.sum()) == tr["targets"], (int(targets.sum()), tr["targets"])
    poi = terrain == 2
    known = np.full((team, side * side), never, np.int64)
    first_seen, finder = np.full(side * side, never, np.int64), np.full(side * side, -1, np.int64)
    delivered = np.full(side * side, never, np.int64)
    for c in common:
        known[:, c] = 0
        delivered[c] = 0
    for r, cells in enumerate(tr["initial_seen"]):
        for c in cells:
            known[r, c] = min(known[r, c], 0)
            if first_seen[c] > 0:
                first_seen[c], finder[c] = 0, r
    for k, f in enumerate(frames):
        t = k + 1
        for r in range(team):
            for c in f["received"][r]:
                known[r, c] = min(known[r, c], t)
            for c in f["seen"][r]:
                known[r, c] = min(known[r, c], t)
                if first_seen[c] > t:
                    first_seen[c], finder[c] = t, r
        for c in f["delivered"]:
            delivered[c] = min(delivered[c], t)
    # Each rover's discovery-bonus potential after every tick, from the definition (PROPOSAL_ADHERENCE.md):
    # 0.25 x (target cells it knows that the lander does not have, + 5 per such POI).
    weight = np.where(targets, 1 + 5 * poi, 0)
    ticks = len(frames)
    phi = np.zeros((ticks + 1, team))
    for t in range(ticks + 1):
        pending = (known <= t) & (delivered > t)[None, :]
        phi[t] = 0.25 * (pending * weight[None, :]).sum(1)
    # Check the reconstruction against the environment's own shaping reward: F_t = gamma * phi(t+1) - phi(t).
    shaping = parts[:, :, 2]
    implied = GAMMA * phi[1:] - phi[:-1]
    err = float(np.abs(implied - shaping).max())
    print(f"{ticks} ticks; potential reconstruction vs env shaping reward: max abs error {err:.4f}")
    cum = parts.cumsum(0)
    data = {
        "episode": EPISODE, "label": "MAPPO · difference rewards + shaping", "map": tr["map_index"], "side": side,
        "ticks": ticks, "terrain": "".join(str(int(v)) for v in terrain),
        "finder": "".join("x" if f < 0 else str(int(f)) for f in finder),
        "firstSeen": [int(min(v, ticks + 1)) for v in first_seen],
        "delivered": [int(min(v, ticks + 1)) for v in delivered],
        "known": [[int(min(v, ticks + 1)) for v in row] for row in known],
        "pos": [f["pos"] for f in frames],
        # cumulative reward parts per rover after each tick (tick 0 = 0), rounded for size
        "team": [0.0] + [round(float(v), 2) for v in cum[:, 0, 0]],
        "difference": [[0.0] + [round(float(v), 2) for v in cum[:, r, 1]] for r in range(team)],
        "phi": [[round(float(v), 2) for v in phi[:, r]] for r in range(team)],
        "shapingCheck": round(err, 4),
    }
    # Relayed home: delivered cells no uploading rover saw itself (the trace's "relayed"), credited to the uploaders
    # that carried them (their map held the cell at the start of the tick), split evenly when several did.
    carried = np.zeros(team)
    for k, f in enumerate(frames):
        uploaders = [s["from"] for s in f["sends"] if s["to_lander"]]
        for c in f["relayed"]:
            had = [r for r in uploaders if known[r, c] <= k]
            for r in had:
                carried[r] += 1 / len(had)
    data["carried"] = [round(float(v)) for v in carried]
    print("relayed cells carried home, per rover:", data["carried"], "of", sum(len(f["relayed"]) for f in frames))
    found = [int(((finder == r) & targets).sum()) for r in range(team)]
    data["found"] = found
    print("cells found first:", found, "| delivered targets:", int(((delivered <= ticks) & targets).sum()))
    print("cumulative team reward per rover:", data["team"][-1])
    print("cumulative difference reward:", [d[-1] for d in data["difference"]])
    print("peak potential:", [max(p) for p in data["phi"]])
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
