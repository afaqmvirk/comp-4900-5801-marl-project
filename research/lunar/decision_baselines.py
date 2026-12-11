"""Validation search and deployment of independent non-learning frontier controllers."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .env import METRICS, OBS_DIM
from .evaluate import uniforms_for, write_csv
from .hybrid import GuidedEnv
from .maps import digest, load_pool


OUT = Path("results/decision/baselines")
VAL = Path("data/val64.npz")
HORIZON = 2048
DRAW = 61513
SCREEN = tuple(range(0, 48, 4))
ALL = tuple(range(48))
QS = (4, 32, 128)


class BaselineController:
    """Create once per fresh batch. Call actions(u) once per synchronous physical step."""
    def __init__(self, env, specification):
        self.env = env
        self.spec = specification
        self.t = 0
        shape = (env.batch_size, env.team_size)
        self.last_shared = np.zeros(shape)
        self.last_report = np.full(shape, -2048, dtype=np.int32)
        self.previous_peer = np.zeros(shape, dtype=bool)

    def actions(self, u):
        s = self.spec
        if s["family"] == "static":
            return self.env.heuristic(s["q"])
        local, mask = self.env.local()
        proposals = local[..., OBS_DIM:].reshape(*mask.shape[:-1], 3, 4)
        if s["family"] == "mixer":
            weights = s["votes"]
            logits = (weights[0]*proposals[..., 0, :] + weights[1]*proposals[..., 1, :]
                      + weights[2]*proposals[..., 2, :]).astype(np.float64)
            logits[..., 2] += s["forward_bias"]
            logits[..., 3] += s["send_bias"]
            weights = np.exp(logits) * mask
            cdf = (weights / weights.sum(axis=-1, keepdims=True)).cumsum(axis=-1)
            cdf[..., -1] = 1.
            return (u[..., None] >= cdf).sum(axis=-1).astype(np.int32)
        if s["family"] != "adaptive":
            raise ValueError(f"Unknown controller family {s['family']}")

        # Guidance inputs 72:96 are the rover's observable scalar features.
        clock = local[..., 72]
        known = local[..., 84]
        late = (clock >= s["switch_time"]) | (known >= s["switch_known"])
        choices = proposals.argmax(axis=-1)
        early = choices[..., QS.index(s["early_q"])]
        endgame = choices[..., QS.index(s["late_q"])]
        action = np.where(late, endgame, early).astype(np.int32)
        if s["unstick"]:
            stuck = (local[..., 95] >= .875) & mask[..., 2]
            action[stuck] = 2
        # A rover can remember the fraction of its own map it last broadcast.
        # Use local changes or a new peer encounter to trigger synchronization.
        peer = local[..., 82] > .5
        if s["peer_gain_cells"]:
            new_data = (known - self.last_shared) * 4096
            age = self.t - self.last_report
            new_peer = peer & ~self.previous_peer & (age >= 16)
            share = peer & (age >= 6) & (
                (new_data >= s["peer_gain_cells"])
                | (new_peer & (new_data >= .25 * s["peer_gain_cells"])))
            action[share & mask[..., 3]] = 3
        sent = action == 3
        self.last_shared[sent] = known[sent]
        self.last_report[sent] = self.t
        self.previous_peer = peer
        self.t += 1
        return action


def evaluate_maps(maps, specification, *, map_ids=None, draw_seed, horizon=HORIZON, batch=48):
    """Return one row per map; map_ids label the supplied grids and index uniform streams."""
    ids = np.arange(len(maps)) if map_ids is None else np.asarray(map_ids, dtype=int)
    if len(ids) != len(maps) or ids.ndim != 1 or not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("A distinct map ID is required for each supplied grid")
    results = []
    for start in range(0, len(maps), batch):
        chunk, mid = maps[start:start+batch], ids[start:start+batch]
        with GuidedEnv(len(chunk), q=32, horizon=horizon) as env:
            env.reset(chunk)
            if specification["family"] == "static":
                final = env.run_heuristic(specification["q"])
            else:
                controller = BaselineController(env, specification)
                for u in uniforms_for(draw_seed, mid, horizon, 3):
                    actions = controller.actions(u)
                    _, done = env.step(actions)
                    if done.all():
                        break
                final = env.metrics()
            for i, index in enumerate(mid):
                results.append(dict(map=int(index), map_hash=digest(chunk[i]),
                                    **{k:float(final[k][i]) for k in METRICS}))
    return results


def candidate_list():
    specs = [{"family":"static", "q":q} for q in (4,16,32,64,128,256,512,1024)]
    # Coefficients refer to the Q=4, Q=32 and Q=128 nominations. Repeated votes
    # sum in logit space. Forward bias permits asymmetric motor action overrides.
    for votes in ((0,0,0), (0,0,3), (0,0,6), (0,3,0), (0,6,0), (3,0,0),
                  (0,2,4), (0,4,2), (1,1,1), (-1,1,4), (1,0,5), (0,3,6)):
        for send in (-4,-2,0,1.5):
            for forward in (0,1.5):
                specs.append(dict(family="mixer", votes=list(votes), send_bias=send,
                                  forward_bias=forward))
    for early, late in ((128,4),(128,32),(32,128),(4,128),(128,128)):
        for clock, known in ((.50,.80),(.75,.93),(.9,.97)):
            for unstick, peer_gain in ((False,0),(True,0),(True,32),(True,128)):
                specs.append(dict(family="adaptive",early_q=early,late_q=late,switch_time=clock,
                                  switch_known=known,unstick=unstick,peer_gain_cells=peer_gain))
    counts = dict(static=0,mixer=0,adaptive=0)
    for s in specs:
        family = s["family"]
        counts[family] += 1
        s["id"] = f"{family}-{counts[family]:03d}"
    return specs


def _worker_start():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
    elif hasattr(os, "nice"):
        os.nice(6)


def _run(job):
    s, ids, horizon = job
    maps = load_pool(VAL)
    return s["id"], evaluate_maps(maps[list(ids)], s, map_ids=ids, draw_seed=DRAW, horizon=horizon)


def rank_key(rows, horizon=HORIZON):
    # Integer completions and total mission times avoid floating-point tie breaks.
    if horizon == 512:
        return (sum(r["coverage_auc"] for r in rows), sum(r["coverage"] for r in rows),
                -sum(int(r["steps"]) for r in rows))
    return (sum(int(r["complete"]) for r in rows), -sum(int(r["steps"]) for r in rows),
            sum(r["coverage_auc"] for r in rows))


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def load_selected(path=None):
    path = Path(path) if path is not None else OUT / "selected.json"
    if path.is_dir():
        path = path / "selected.json"
    payload = path.read_bytes().replace(b"\r\n",b"\n")
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Baseline selection seal disagrees with {path}")
    data = json.loads(payload)
    if behavior_hash() != data["controller_source_sha256"]:
        raise ValueError("Controller implementation differs from the frozen validation search")
    return data["controllers"]


def behavior_hash():
    # Normalize source line endings across Git checkouts.
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tune(workers, out=OUT, horizon=HORIZON):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"selected.sha256").exists():
        raise FileExistsError(f"Existing frozen selection at {out}")
    maps = load_pool(VAL)
    if maps.shape != (48,64,64):
        raise ValueError("Expected the original 48-map 64x64 validation suite")
    specs = candidate_list()
    remaining = tuple(i for i in ALL if i not in SCREEN)
    (out/"candidates.json").write_bytes(canonical(specs))
    raws, ledger, experiments = {}, [], []

    def record(stage, cid, rows):
        for r in rows:
            experiments.append({"stage":stage, "candidate":cid, **r})
        ledger.append(dict(stage=stage, candidate=cid, maps=len(rows),
                           completions=sum(int(r["complete"]) for r in rows),
                           **{k:float(np.mean([r[k] for r in rows])) for k in METRICS}))

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_start) as executor:
        jobs = [(s, ALL if s["family"]=="static" else SCREEN, horizon) for s in specs]
        for cid, result in executor.map(_run, jobs):
            raws[cid] = result
            record("full" if cid.startswith("static-") else "screen", cid, result)
        write_csv(out/"candidate_scores.csv",ledger)
        # Each family advances its 12 highest-ranked candidates. Also advance the
        # best pure high-Q and pure nominal-Q stochastic mixtures, so an extreme
        # but reliable single-proposer bias remains represented in the final race.
        selected = []
        for family in ("mixer","adaptive"):
            family_specs = [s for s in specs if s["family"]==family]
            order = sorted(family_specs,key=lambda s:rank_key(raws[s["id"]],horizon),reverse=True)
            finalists = order[:12]
            if family=="mixer":
                for axis in (1,2):
                    pure = next(s for s in order if s["votes"][axis]>0 and sum(
                        abs(w) for j,w in enumerate(s["votes"]) if j!=axis)==0)
                    if pure not in finalists:
                        finalists.append(pure)
                # A pre-search throughput check exercised this specific family
                # member, so retain it regardless of its screening rank.
                anchor = next(s for s in order if s["votes"]==[0,2,4] and
                              s["send_bias"]==-2 and s["forward_bias"]==0)
                if anchor not in finalists:
                    finalists.append(anchor)
            selected.extend(finalists)
        for cid, extra in executor.map(_run, [(s, remaining,horizon) for s in selected]):
            by_id = {r["map"]:r for r in raws[cid]+extra}
            raws[cid] = [by_id[i] for i in ALL]
            record("full",cid,raws[cid])
    winners = {}
    for family in ("static","mixer","adaptive"):
        eligible = [s for s in specs if s["family"]==family and len(raws[s["id"]])==48]
        winners[family] = max(eligible,key=lambda s:rank_key(raws[s["id"]],horizon))
    write_csv(out/"candidate_scores.csv",ledger)
    write_csv(out/"candidate_episodes.csv",experiments)
    overall = max(winners,key=lambda family:rank_key(raws[winners[family]["id"]],horizon))
    validation = {family:next(row for row in ledger if row["stage"]=="full" and
                              row["candidate"]==spec["id"]) for family,spec in winners.items()}
    metadata = dict(controllers=winners, cross_family_winner=overall, validation_metrics=validation,
                    validation_pool=VAL.as_posix(),
                    validation_raw_sha256=digest(maps), controller_source_sha256=behavior_hash(),
                    candidate_spec_sha256=hashlib.sha256(canonical(specs)).hexdigest(),
                    draw_seed=DRAW, horizon=horizon, team=3, screens=list(SCREEN),
                    selection=("maximize completions, minimize total capped steps, maximize summed area; earlier candidate breaks ties"
                               if horizon==2048 else
                               "maximize summed area, maximize summed final coverage, minimize total capped steps; earlier candidate breaks ties"),
                    validation_scores_sha256=hashlib.sha256((out/"candidate_scores.csv").read_bytes()).hexdigest())
    payload = canonical(metadata)
    (out/"selected.json").write_bytes(payload)
    (out/"selected.sha256").write_text(hashlib.sha256(payload).hexdigest()+"\n",encoding="ascii")
    for family,winner in winners.items():
        group = raws[winner["id"]]
        print(family,winner,"completion",np.mean([r["complete"] for r in group]),
              "steps",np.mean([r["steps"] for r in group]),
              "area",np.mean([r["coverage_auc"] for r in group]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--horizon", choices=(512,2048), type=int, default=HORIZON)
    opts = parser.parse_args()
    destination = opts.out or (OUT if opts.horizon==HORIZON else OUT.with_name("baselines_short"))
    tune(opts.workers,destination,opts.horizon)
