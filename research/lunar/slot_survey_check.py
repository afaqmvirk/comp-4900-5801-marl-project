"""Independent receipts for the frozen learned frontier study."""
import csv
from collections import deque
import json
from pathlib import Path

import numpy as np

from .decision_experiment import file_sha
from .maps import digest, load_pool
from .slot_env import SlotEnv, verify_slot_trace


ROOT = Path("results/slot/survey")
DEST = ROOT/"audit"
METRICS = ("unique_cells", "unique_pois", "coverage", "poi_coverage", "objective")
SEEDS = (37, 71, 109, 137, 167, 199)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, obj):
    (DEST/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def trace_mission(grid, map_id, protocol, motor, expected):
    """Deploy a single lane, reconstruct the role protocol and verify each executed step."""
    trace = dict(horizon=512, period=8, terrain=grid.tolist(), frames=[])
    contact = deque(maxlen=16)
    sent = np.zeros(3, dtype=int)
    rng = np.random.default_rng(np.random.SeedSequence([791901, map_id]))
    with SlotEnv(1) as env:
        env.reset(grid[None])
        for t in range(512):
            state = env.state()
            x, mask = env.local()
            command = motor.motor(env, x, mask, rng.random((1,3)))
            t1 = t+1
            contact.append(x[0,:,81].copy())
            grant = 0
            if t1 % 8 == 0:
                s = env.slot()
                requester, holder = int(s["requester"][0]), int(s["holder"][0])
                private = np.array([s["pending"][0], s["pending_poi"][0], s["direct"][0], s["peer"][0],
                                    np.mean(contact,axis=0), t-sent, np.full(3,t/512), x[0,:,84]]).T
                context = np.array([int(t >= 256)])
                bit = protocol.encode(context,private[[requester]])
                grant = int(protocol.grant(context,private[[holder]],bit)[0])
            reward, done = env.step(command,grant)
            end = env.audit()
            m = env.metrics()
            sender = int(end["last_sender"][0])
            if sender >= 0:
                sent[sender] = t1
            trace["frames"].append(dict(t=t1,pos=state["pos"][0].tolist(),heading=state["heading"][0].tolist(),
                 motors=command[0].tolist(),grant=grant,actions=end["last_actions"][0].tolist(),
                 team_reward=float(reward[0,0,0]),coverage=float(m["coverage"][0]),
                 relay_cells=int(m["relay_cells"][0]),sends=int(m["sends"][0])))
            if done[0]:
                break
        trace.update(end_pos=end["pos"][0].tolist(), end_heading=end["heading"][0].tolist(),
                     final_metrics={k:float(v[0]) for k,v in m.items()})
    verified = verify_slot_trace(trace)
    for k in trace["final_metrics"]:
        np.testing.assert_allclose(verified[k],float(expected[k]),rtol=0,atol=1e-9)
    assert verified["contested"] == int(expected["contested"])
    assert verified["empty"] == int(expected["empty_slots"])
    assert verified["granted"] == end["granted"][0].tolist()
    cells = round(verified["coverage"]*int(expected["target"]))
    pois = round(verified["poi_coverage"]*int(expected["total_pois"]))
    assert [cells,pois] == [int(expected[k]) for k in METRICS[:2]]
    return dict(map=map_id,map_hash=digest(grid),cells=cells,pois=pois,**verified)


def audit(raw_only=False):
    from .slot_hand import HandPolicy, load_selected
    from .slot_hybrid import load_motor
    from .slot_mission import Transfer
    from .slot_survey import Survey

    DEST.mkdir(exist_ok=True)
    seal = json.loads((ROOT/"seal.json").read_text())
    if seal["seeds"] != list(SEEDS) or seal["split"] != 98201:
        raise ValueError("The registered survey seed panel changed")
    if any(file_sha(p)!=sha for p,sha in seal["files"].items()):
        raise ValueError("Sealed survey inputs have changed")
    maps = load_pool(ROOT/"maps.npz")
    ids = [digest(g) for g in maps]
    if len(set(ids))!=384 or ids!=json.loads((ROOT/"map_ids.json").read_text())["ids"]:
        raise ValueError("Invalid survey map list")
    endpoints = {m:[] for m in ("learned","sham","initial","hand_scorer","old_frontier")}
    rows_by_panel, raw = {}, {}
    means, checks = [], []
    reported_means = {} if raw_only else {(r["radio"],r["method"],r["metric"]):float(r["mean"]) for r in read(ROOT/"means.csv")}
    reported_ci = {} if raw_only else {(r["radio"],r["comparison"],r["metric"]):r for r in read(ROOT/"contrasts.csv")}
    count = np.array([(g!=1).sum()-4 for g in maps])
    pois = np.array([(g==2).sum() for g in maps])
    # Recreate the registered multinomial resamples and evaluate each draw as a
    # separate weighted two-way sum. The reference uses a chained matrix product.
    rng = np.random.default_rng(712491)
    rng.multinomial(1,[1.],size=10000)
    seed_weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS),1/len(SEEDS)), size=10000)
    map_weights = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), size=10000)
    for radio in ("hand","transfer"):
        panels = {}
        for method in endpoints:
            seeds = (0,) if method in ("hand_scorer","old_frontier") else SEEDS
            groups = []
            for seed in seeds:
                path = ROOT/"episodes"/radio/method/f"{seed}.csv"
                rows = read(path)
                raw[f"{radio}/{method}/{seed}"] = file_sha(path)
                if (len(rows)!=len(ids) or [row["map_hash"] for row in rows]!=ids
                    or any(int(r["map"])!=i or int(r["draw"])!=791901 for i,r in enumerate(rows))):
                    raise ValueError(f"Mismatched maps or action draws in {path}")
                data = np.array([[float(row[k]) for k in METRICS] for row in rows])
                np.testing.assert_array_equal([int(r["target"]) for r in rows],count)
                np.testing.assert_array_equal([int(r["total_pois"]) for r in rows],pois)
                np.testing.assert_array_equal(data[:,:2],data[:,:2].astype(int))
                np.testing.assert_allclose(data[:,2],data[:,0]/count,rtol=0,atol=1e-12)
                np.testing.assert_allclose(data[:,3],data[:,1]/pois,rtol=0,atol=1e-12)
                np.testing.assert_allclose(data[:,4],data[:,2:4].mean(axis=1),rtol=0,atol=1e-12)
                if np.any(data<0) or np.any(data[:,2:] > 1) or not np.isfinite(data).all():
                    raise ValueError("Invalid outcome")
                groups.append(data)
                if method in ("hand_scorer","old_frontier") or (seed==37 and method=="learned"):
                    rows_by_panel[radio,method] = rows[:2]
            panels[method] = np.stack(groups)
            for k,name in enumerate(METRICS):
                result = float(panels[method][:,:,k].mean())
                if not raw_only:
                    np.testing.assert_allclose(result,reported_means[radio,method,name],rtol=0,atol=1e-9)
                means.append(dict(radio=radio,method=method,metric=name,mean=result))
        for other in ("hand_scorer","old_frontier","sham","initial"):
            differences = panels["learned"]-panels[other]
            for k,name in enumerate(METRICS[:4]):
                d = differences[:,:,k]
                per_seed = d.mean(axis=1)
                b = np.einsum("bs,sm,bm->b", seed_weights, d, map_weights, optimize=True)/(len(SEEDS)*len(ids))
                low,high = np.quantile(b,[.05/12,1-.05/12])
                if not raw_only:
                    original = reported_ci[radio,"learned_minus_"+other,name]
                    np.testing.assert_allclose([d.mean(),low,high],[float(original[q]) for q in
                                               ("mean","low99167","high99167")],rtol=0,atol=1e-9)
                    assert (per_seed>0).sum()==int(original["positive_seeds"])
                checks.append(dict(radio=radio,control=other,metric=name,difference=float(d.mean()),
                                   interval=[float(low),float(high)],seed_differences=per_seed.tolist()))
    if len(raw)!=40 or len(checks)!=32 or len(means)!=50:
        raise ValueError("Incomplete survey panels or summary tables")
    motion = dict(learned=Survey(json.loads((ROOT/"fit/37/selected.json").read_text())["learned"]),
                  hand_scorer=Survey(json.loads((ROOT/"fit/hand.json").read_text())["vector"]),
                  old_frontier=load_motor(101,"hand_nav"))
    protocols = dict(hand=HandPolicy(load_selected()["joint"]),transfer=Transfer())
    replayed = []
    for (p, method), rows in rows_by_panel.items():
        for i,r in enumerate(rows):
            replayed.append(dict(radio=p,motor=method,**trace_mission(maps[i],i,protocols[p],motion[method],r)))
    save("one_lane_replays.json",replayed)
    save("intervals.json",checks)
    save("means.json",means)
    save("verified.json",dict(map_split=98201,training_seeds=SEEDS,maps=len(ids),
         raw_files=raw,complete_episodes=len(ids)*len(raw),compared_with_reference=not raw_only,
         reconstructed_means=len(means),
         rebuilt_bootstrap_intervals=len(checks),independent_replays=len(replayed),
         reconstructed_ticks=sum(row["steps"] for row in replayed),source=file_sha(__file__),
         seal=file_sha(ROOT/"seal.json"),protocol=file_sha("SURVEY_PROTOCOL.md")))
    print(f"Verified {len(ids)*len(raw)} survey outcomes, {len(checks)} crossed intervals and {len(replayed)} independent single-lane replays",flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-only",action="store_true",help="Reconstruct from episode CSVs before reference summaries are available")
    audit(p.parse_args().raw_only)
