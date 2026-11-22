"""Rebuild one matched holdout trajectory per frozen radio with the independent oracle."""
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lunar.maps import digest, load_pool
from lunar.slot_env import SlotEnv, verify_slot_trace
from lunar.slot_forkfit import load_policy as fork
from lunar.slot_hand import bank, HandPolicy
from lunar.slot_mission import evaluate, Transfer
from lunar.slot_residual import load_policy as residual


def main():
    root = Path(__file__).resolve().parent
    roster = json.loads((root/"seal.json").read_text())
    maps = load_pool(root/"maps.npz")[:1]
    nav, draw = roster["navs"][0], roster["draws"][0]
    probabilities = json.loads(Path("results/slot/bit_rates/fork_0.json").read_text())["probabilities"]
    records = []
    for name in roster["policies"]:
        if name.startswith("h"):
            model = HandPolicy(next(s for s in bank() if s["id"] == name))
        else:
            model = Transfer() if name == "transfer" else residual() if name == "residual" else fork()
        mode = {"fork_silence": "silence", "fork_resampled": "resampled"}.get(name, "true")
        trace = dict(terrain=maps[0].tolist(), horizon=512, period=8, frames=[])

        class Recorded(SlotEnv):
            def step(self, motor, grant=None):
                start = self.audit()
                reward, done = super().step(motor, grant)
                end, metrics = self.audit(), self.metrics()
                trace["frames"].append(dict(t=int(end["t"][0]), pos=start["pos"][0].tolist(),
                     heading=start["heading"][0].tolist(), motors=motor[0].tolist(), grant=int(grant[0]),
                     actions=end["last_actions"][0].tolist(), coverage=float(metrics["coverage"][0]),
                     relay_cells=int(metrics["relay_cells"][0]), sends=int(metrics["sends"][0]),
                     team_reward=float(reward[0,0,0])))
                if done[0]:
                    trace.update(end_pos=end["pos"][0].tolist(), end_heading=end["heading"][0].tolist(),
                                 final_metrics={k:float(v[0]) for k,v in metrics.items()})
                return reward, done

        with patch("lunar.slot_env.SlotEnv", Recorded):
            row, = evaluate(maps, model, navigator_seed=nav, draw=draw, bit_mode=mode, bit_rates=probabilities)
        result = verify_slot_trace(trace)
        with (root/"episodes"/f"{name}_{nav}_{draw}.csv").open(newline="") as f:
            archived = next(csv.DictReader(f))
        if archived["map_hash"] != digest(maps[0]):
            raise ValueError("Wrong archived terrain")
        for k in trace["final_metrics"]:
            if not np.isclose(result[k],float(archived[k]), atol=2.e-7):
                raise ValueError(f"Independent reconstruction disagrees about {name} {k}")
        terrain = maps[0]
        target = int((terrain!=1).sum()) - 4
        total_pois = int((terrain==2).sum())
        counts = [round(result["coverage"]*target), round(result["poi_coverage"]*total_pois)]
        if counts != [int(archived["unique_cells"]),int(archived["unique_pois"])]:
            raise ValueError("Independent terminal counts differ")
        if result["contested"] != int(row["contested"]):
            raise ValueError("Independent slot classification differs")
        records.append(dict(policy=name, nav=nav, draw=draw, map=0, map_hash=digest(maps[0]),
                            verified_ticks=len(trace["frames"]), cells=counts[0], pois=counts[1], **result))
    (root/"replay_checks.json").write_text(json.dumps(records,indent=2)+"\n", encoding="utf8")
    print(f"Verified {len(records)} matched guard trajectories against the independent packet/geometry oracle")


if __name__ == "__main__":
    main()
