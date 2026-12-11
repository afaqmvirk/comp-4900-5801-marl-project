"""Zero-shot 512-step hazard-density stress tests of learned primitive rover actions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .decision_baselines import load_selected
from .decision_experiment import PRIMITIVE, checkpoint, file_sha, read_csv, simulate, table_path
from .evaluate import write_csv
from .extension_analysis import bootstrap_plan, estimate
from .maps import digest, load_pool, make_map


OUT = Path("results/decision/terrain")
SHORT = Path("results/decision/baselines_short")
SUITES = {"sparse": (.08, 86281), "dense": (.25, 86283)}
DRAW, COUNT, HORIZON = 629931, 128, 512
LEARNED = ("trained", "compressed", "trained_move", "trained_send")
HAND = "short_adaptive"
METHODS = (*LEARNED, HAND)
PAIRS = (("trained", "compressed"), ("trained", HAND), ("trained_move", "trained_send"),
         ("trained_move", "compressed"), ("trained_send", "compressed"),
         ("trained", "trained_move"), ("trained", "trained_send"))
METRICS = ("coverage_auc", "coverage", "complete", "poi_time", "steps", "sends", "relay_cells")
PLAN = {
    "question": "Do the frozen primitive learned decisions transfer across denser and sparser hazard fields?",
    "scale": 64, "team_size": 3, "horizon": HORIZON, "maps_per_suite": COUNT, "draw_seed": DRAW,
    "requested_hazard_share_and_split": SUITES, "map_rng": "[58014900, split] in original make_map",
    "training_seeds": list(PRIMITIVE), "controllers": METHODS, "paired_contrasts": PAIRS,
    "primary_endpoint": "coverage_auc: average fraction of targets delivered over all 512 joint ticks",
    "primary_contrasts": PAIRS[:2], "published_metrics": METRICS,
    "hand": "Best family on preexisting short-horizon validation (adaptive-019), run once per map.",
    "pairing": "One per-map action stream shared across controllers and training seeds; distinct terrain pools. "
               "Resample shared map IDs and paired training seeds in a 10,000-draw crossed percentile bootstrap. "
               "Fixed hand alone has map-only uncertainty.",
    "scope": "Separate frozen terrain stress test. Report both suites and all controls. No tuning on either suite.",
}


def sealed(path, data):
    content = json.loads(json.dumps(data))
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"Frozen evidence differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def source_plan():
    sealed(OUT / "protocol.json", PLAN)
    hand = load_selected(SHORT)
    selection = json.loads((SHORT / "selected.json").read_text())
    if (selection["cross_family_winner"], hand["adaptive"]["id"], selection["horizon"]) != ("adaptive", "adaptive-019", 512):
        raise ValueError("Unexpected best short-horizon control")
    files = [SHORT / "selected.json", Path("lunar/decision_experiment.py"),
             Path("lunar/decision_baselines.py"), Path("lunar/maps.py")]
    for seed in PRIMITIVE:
        actor = checkpoint("primitive", seed)
        table = table_path("primitive", seed)
        fit = json.loads(table.with_suffix(".json").read_text())
        if fit["policy"] != file_sha(actor) or fit["table_sha"] != file_sha(table):
            raise ValueError(f"Frozen compressed table does not match seed {seed}")
        files.extend((actor, table, table.with_suffix(".json")))
    sealed(OUT / "controllers.json", {"protocol_sha256": file_sha(OUT/"protocol.json"),
                                      "files": {p.as_posix():file_sha(p) for p in files}, "hand":hand["adaptive"]})


def prepare():
    source_plan()
    old = {digest(grid) for path in sorted(Path("data").rglob("*.npz")) for grid in load_pool(path)}
    save = OUT / "maps"
    save.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, (density, split) in SUITES.items():
        rng = np.random.default_rng(np.random.SeedSequence([58014900, split]))
        grids, rejected, repaired = [], 0, 0
        while len(grids) < COUNT:
            field, filled = make_map(rng, 64, density)
            if field is None:
                rejected += 1
                continue
            if digest(field) in old:
                raise ValueError(f"Repeated terrain in {name}")
            old.add(digest(field))
            repaired += filled
            grids.append(field)
        maps = np.stack(grids)
        path = save / f"{name}.npz"
        if path.exists():
            np.testing.assert_array_equal(load_pool(path), maps)
        else:
            np.savez_compressed(path, maps=maps)
        info[name] = {"raw_sha256":digest(maps), "map_hashes":[digest(m) for m in maps],
                      "actual_hazards":float((maps==1).mean()), "rejected_maps":rejected,
                      "repaired_cells":repaired, "entropy":[58014900,split]}
    sealed(OUT / "terrains.json", info)


def seeds_for(method):
    return (0,) if method == HAND else PRIMITIVE


def existing_jobs():
    return [(suite, method, seed) for seed in (*PRIMITIVE, 0) for suite in SUITES for method in METHODS
            if seed in seeds_for(method)]


def raw_path(suite, method, seed):
    return OUT / "episodes" / suite / method / f"{seed}.csv"


def run_worker(index, n):
    if os.name == "posix":
        os.nice(7)
    spec = json.loads((OUT / "controllers.json").read_text())["hand"]
    pools = {s:load_pool(OUT/"maps"/f"{s}.npz") for s in SUITES}
    for suite, method, seed in existing_jobs()[index::n]:
        path = raw_path(suite, method, seed)
        if path.exists():
            continue
        rows = simulate("primitive",method,seed,DRAW,pools[suite],spec=spec if method==HAND else None)
        write_csv(path,[{"suite":suite,"method":method,"seed":seed,**r} for r in rows])
    print(f"Terrain worker {index+1}/{n} completed", flush=True)


def launch(workers):
    prepare()
    def shard(index):
        flags = {"creationflags":subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable,"-m","lunar.decision_terrain","shard","--index",str(index),
                        "--workers",str(workers)],check=True,env=env,**flags)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(shard, range(workers)))
    summarize()
    verify()


def raw_group(suite, method, map_hashes):
    seeds = seeds_for(method)
    group = defaultdict(list)
    for seed in seeds:
        rows = read_csv(raw_path(suite,method,seed))
        if [int(r["map"]) for r in rows] != list(range(COUNT)) or [r["map_hash"] for r in rows] != map_hashes:
            raise ValueError(f"Invalid paired episode IDs for {suite}/{method}/{seed}")
        if any((r["suite"],r["method"],int(r["seed"]),int(r["draw"])) != (suite,method,seed,DRAW) for r in rows):
            raise ValueError("Wrong condition label or paired random draw")
        for key in METRICS:
            col = np.array([float(r[key]) for r in rows])
            if not np.isfinite(col).all() or (col < 0).any():
                raise ValueError(f"Invalid metric {key}")
            group[key].append(col)
    data = {k:np.stack(cols) for k,cols in group.items()}
    if ((data["coverage_auc"]>data["coverage"]+1e-10).any() or (data["coverage"]>1.).any()
            or ((data["steps"]<HORIZON) & (data["complete"]==0)).any() or (data["steps"]>HORIZON).any()):
        raise ValueError("Invalid delivery area or finite horizon")
    return data


def seed_intervals(values, seeds):
    weights, _, _ = bootstrap_plan(1, values.shape[1])
    bounds = np.percentile(values @ weights, [2.5, 97.5], axis=1)
    return [{"seed":seed,"mean":mean,"map_low":low,"map_high":high}
            for seed,mean,low,high in zip(seeds, values.mean(axis=1), *bounds)]


def summarize():
    summaries, differences, seed_means, seed_diffs = [],[],[],[]
    for suite in SUITES:
        ids = [digest(m) for m in load_pool(OUT/"maps"/f"{suite}.npz")]
        groups = {method:raw_group(suite,method,ids) for method in METHODS}
        for method,data in groups.items():
            for key,a in data.items():
                summaries.append(dict(suite=suite,method=method,metric=key,**estimate(a)))
                seed_means.extend(dict(suite=suite,method=method,metric=key,**record)
                                  for record in seed_intervals(a, seeds_for(method)))
        for left,right in PAIRS:
            for key in METRICS:
                d = groups[left][key] - groups[right][key]
                label = left+"_minus_"+right
                differences.append(dict(suite=suite,contrast=label,metric=key,**estimate(d)))
                seed_diffs.extend(dict(suite=suite,contrast=label,metric=key,**record)
                                  for record in seed_intervals(d, PRIMITIVE))
    for name, rows in (("summary",summaries),("contrasts",differences),("seed_means",seed_means),
                       ("seed_contrasts",seed_diffs)):
        write_csv(OUT / f"{name}.csv", rows)


def verify():
    source_plan()
    info = json.loads((OUT/"terrains.json").read_text())
    spec = json.loads((OUT/"controllers.json").read_text())["hand"]
    prior = {digest(m) for p in Path("data").rglob("*.npz") for m in load_pool(p)}
    rows_total = 0
    endpoints = {}
    stored = {(r["suite"], r["contrast"], r["metric"]):r for r in read_csv(OUT/"contrasts.csv")}
    audited = 0
    for suite in SUITES:
        maps = load_pool(OUT/"maps"/f"{suite}.npz")
        ids = [digest(m) for m in maps]
        if (len(set(ids))!=COUNT or set(ids)&prior or ids!=info[suite]["map_hashes"]
                or digest(maps)!=info[suite]["raw_sha256"]):
            raise ValueError(f"Terrain audit failed for {suite}")
        prior.update(ids)
        averages = {}
        for method in METHODS:
            data = raw_group(suite,method,ids)
            averages[method] = {key:m.mean(axis=1) for key,m in data.items()}
            rows_total += data["coverage_auc"].size
            # Replay the first original vectorized lane after saving, one seed per algorithm.
            seed = seeds_for(method)[0]
            row = simulate("primitive",method,seed,DRAW,maps[:1],spec=spec if method==HAND else None)[0]
            for key in METRICS:
                np.testing.assert_allclose(float(row[key]),data[key][0,0],rtol=0,atol=1e-12)
            for s in seeds_for(method):
                p = raw_path(suite,method,s)
                endpoints[p.relative_to(OUT).as_posix()] = file_sha(p)
        for left, right in PAIRS:
            for key in METRICS:
                # Average within seed before subtracting; the published analysis
                # takes differences of matched episodes first.
                seed_deltas = averages[left][key] - averages[right][key]
                r = stored[suite, left+"_minus_"+right, key]
                np.testing.assert_allclose(float(r["mean"]), seed_deltas.mean(), rtol=0, atol=1e-10)
                if (int(r["seeds"]), int(r["maps"])) != (len(PRIMITIVE), COUNT):
                    raise ValueError("Incorrect crossed-bootstrap sample units")
                audited += 1
    if rows_total != 10496:
        raise ValueError(f"Expected 10,496 mission rows, found {rows_total}")
    sealed(OUT/"verification.json", {"episodes":rows_total,"missions_replayed":len(METHODS)*len(SUITES),
                                     "controllers_sha256":file_sha(OUT/"controllers.json"),
                                     "terrain_manifest_sha256":file_sha(OUT/"terrains.json"),"raw_files":endpoints})
    sealed(OUT/"comparison_check.json", {"contrasts_audited":audited,"analysis_files":
           {n:file_sha(OUT/n) for n in ("contrasts.csv","summary.csv","seed_means.csv","seed_contrasts.csv")}})
    print(f"Verified {rows_total} archived episodes, 10 single-lane replays and {audited} contrast estimates.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan","prepare","run","summarize","verify","shard"])
    p.add_argument("--workers", type=int, choices=[1,2,3], default=3)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    if a.action=="plan": source_plan()
    elif a.action=="prepare": prepare()
    elif a.action=="run": launch(a.workers)
    elif a.action=="summarize": summarize()
    elif a.action=="verify": verify()
    else:
        if not 0<=a.index<a.workers:
            p.error("Invalid shard index")
        run_worker(a.index,a.workers)


if __name__=="__main__":
    main()
