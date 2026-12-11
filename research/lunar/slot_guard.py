"""Multi-navigator hand-rule selection and sealed independent radio comparison."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from .decision_experiment import checkpoint, file_sha
from .evaluate import write_csv
from .maps import digest, load_pool, make_map
from . import slot_hand as hand


OUT = Path("results/slot/guard")
MAP = OUT / "maps.npz"
VALID = Path("data/val64.npz")
NAVS = tuple(range(101, 1011, 101))
SELECT = (101, 303, 505, 808, 1010)
DRAW = (931771, 931789)
SPLIT, N = 98171, 192
SCREEN = tuple(range(0, 48, 4))
FINAL = tuple(i for i in range(48) if i not in SCREEN)
FIELDS = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois",
          "coverage_auc", "contested", "sends", "requester_wins", "bit_one", "relay_cells")
EFFECT = ("objective", "coverage", "poi_coverage", "unique_cells", "unique_pois")
RATES = Path("results/slot/bit_rates/fork_0.json")
POLICIES = {"transfer": "true", "fork": "true", "residual": "true", "fork_silence": "silence",
            "fork_resampled": "resampled"}


def freeze(path, record):
    value = json.loads(json.dumps(record, allow_nan=False))
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Changed frozen record {path}")
    else:
        hand._write(path, value)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def make_protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "protocol.json", dict(
        screen_candidates=313, screen_maps=SCREEN, screen_navs=SELECT, draw=hand.DRAW,
        screen="Top 12 distinct endpoint delivery-vector signatures per endpoint across every navigator and map; always include h252.",
        validation_maps=FINAL, validation_navs=SELECT, validation_sha256=file_sha(VALID),
        validation="Finalist ranking only on remaining 36 maps, average equally across navigator and map. Precedence and deterministic tie-break follow the sealed bank.",
        ranks=hand.RANK, immutable_bank=file_sha(hand.ROOT / "candidates.json"), guard_split=SPLIT,
        guard_count=N, guard_draws=DRAW, guard_navigators=NAVS, horizon=512, period=8,
        controls=POLICIES, rate_source=RATES.as_posix(),
        primary="Frozen fork versus selected multi-navigator joint hand. Both final cell and POI counts; report paired cell and POI fractions, too.",
        additional="Compare every learned radio with each of the three endpoint winners and h252, and compare fork true with silence and independently sampled training-marginal bits.",
        intervals="10,000 crossed bootstrap resamples of navigator and map after averaging paired differences over two fixed draws. 95% pointwise percentile intervals, plus 97.5% per endpoint for the two primary counts. Fixed learned radio weights.",
    ))


def candidate_chunk(args):
    from .slot_mission import evaluate
    nav, ids, specs = args
    maps = val()[list(ids)]
    n = len(ids)
    records = evaluate(np.tile(maps, (len(specs), 1, 1)), hand._PackedPolicy(specs, n),
                       map_ids=np.tile(ids, len(specs)), navigator_seed=nav, draw=hand.DRAW,
                       batch=n*len(specs), bit_mode=specs[0]["bit_mode"])
    return [dict(id=specs[i//n]["id"], nav=nav, map=r["map"], map_hash=r["map_hash"],
                 **{k: r[k] for k in FIELDS}) for i, r in enumerate(records)]


@lru_cache(maxsize=1)
def val():
    return load_pool(VALID)


def candidate_scores(rows, ids, stage):
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    expected = [(nav, i) for nav in SELECT for i in ids]
    summaries, signatures = [], {}
    for name, sample in sorted(groups.items()):
        sample = sorted(sample, key=lambda r: (int(r["nav"]), int(r["map"])))
        keys = [(int(r["nav"]), int(r["map"])) for r in sample]
        if keys != expected:
            raise ValueError(f"Invalid selection panel for {name}")
        signatures[name] = tuple((int(r["unique_cells"]), int(r["unique_pois"])) for r in sample)
        summaries.append(dict(id=name, stage=stage, maps=len(ids), seeds=len(SELECT),
                              **{k: float(np.mean([float(r[k]) for r in sample])) for k in FIELDS}))
    for endpoint in hand.RANK:
        for rank, row in enumerate(hand.ranking(summaries, endpoint), 1):
            row["rank_"+endpoint] = rank
    return summaries, signatures


def shortlist(scores, sig):
    finalists = {"h252"}
    for endpoint in hand.RANK:
        seen = set()
        for record in hand.ranking(scores, endpoint):
            key = record["id"]
            if sig[key] in seen:
                continue
            seen.add(sig[key])
            finalists.add(key)
            if len(seen) == 12:
                break
    return sorted(finalists)


def select(workers):
    make_protocol()
    if (OUT/"selection.json").exists():
        return
    specs = hand.bank()
    if specs != json.loads((hand.ROOT/"candidates.json").read_text()) or len(specs) != 313:
        raise ValueError("Hand policy bank changed")
    with ProcessPoolExecutor(workers, initializer=hand._worker_setup) as ex:
        for name, ids in (("screen", SCREEN), ("final", FINAL)):
            raw = OUT / f"{name}_episodes.csv"
            if raw.exists():
                rows = read_csv(raw)
            else:
                tasks = []
                group_size = max(1, 96//len(ids))
                for nav in SELECT:
                    for mode in ("true", "coin"):
                        group = [s for s in specs if s["bit_mode"] == mode]
                        tasks.extend((nav, ids, group[i:i+group_size]) for i in range(0, len(group), group_size))
                rows = [r for block in ex.map(candidate_chunk, tasks) for r in block]
                write_csv(raw, rows)
            scores, signatures = candidate_scores(rows, ids, name)
            write_csv(OUT/f"{name}_ranks.csv", scores)
            if name == "screen":
                names = shortlist(scores, signatures)
                specs = [s for s in specs if s["id"] in names]
                print(f"Screened 313 policies on 5 navigators; {len(specs)} finalists", flush=True)
            else:
                winners = {e:hand.ranking(scores, e)[0]["id"] for e in hand.RANK}
                freeze(OUT/"selection.json", dict(winners=winners, finalists=names, validation_navs=SELECT,
                       validation_ids=ids, parent="h252", source=file_sha(hand.ROOT/"candidates.json"),
                       evidence={n:file_sha(OUT/n) for n in ("protocol.json", "screen_episodes.csv", "screen_ranks.csv",
                                                              "final_episodes.csv", "final_ranks.csv")}))
                print("Selected", winners, flush=True)


def history():
    """Read terrain arrays only. Historical outcome files are never inputs."""
    files = set(Path("data").rglob("*.npz")) | set(Path("results/decision/terrain/maps").glob("*.npz"))
    # Supplementary mission studies may keep their new terrains under results.
    files.update(p for p in Path("results/slot").rglob("maps.npz") if p.parent != OUT)
    existing = set()
    for f in sorted(files):
        with np.load(f, allow_pickle=False) as z:
            if "maps" in z:
                existing.update(digest(x) for x in z["maps"])
    return existing, sorted(p.as_posix() for p in files)


def terrains():
    if not MAP.is_file():
        rng = np.random.default_rng(np.random.SeedSequence([58014900, SPLIT]))
        maps = []
        while len(maps) < N:
            g, _ = make_map(rng, 64, .15)
            if g is not None:
                maps.append(g)
        np.savez_compressed(MAP, maps=np.stack(maps))
    grids = load_pool(MAP)
    identities = [digest(g) for g in grids]
    old, _ = history()
    if len(grids) != N or len(set(identities)) != N or old.intersection(identities):
        raise ValueError("Guard terrain overlaps a previous mission")
    freeze(OUT/"maps.json", dict(split=SPLIT, count=N, raw=digest(grids), ids=identities))


def sources():
    names = ["slot_guard", "slot_mission", "slot_env", "slot_hand", "slot_forkfit", "slot_residual",
             "env", "maps", "evaluate", "decision_experiment", "learn"]
    files = [Path("lunar")/(s+".py") for s in names]
    files += [Path("native")/s for s in ("sim.cpp", "sim.hpp", "features.cpp", "features.hpp", "bridge.cpp", "slot_bridge.cpp")]
    files += [checkpoint("primitive", n) for n in NAVS]
    files += [Path("results/decision/relay_offline/runs/121.npz"),
              Path("results/slot/forkfit/selection.json"), Path("results/slot/forkfit/coarse_16.json"),
              hand.ROOT/"candidates.json", hand.ROOT/"selected.json", hand.ROOT/"selected.sha256",
              Path("results/slot/residual/selected.json"), Path("results/slot/residual/selected.sha256"), RATES,
              OUT/"selection.json", OUT/"maps.json", OUT/"protocol.json"]
    return {p.as_posix():file_sha(p) for p in files}


def seal():
    terrains()
    chosen = json.loads((OUT/"selection.json").read_text())
    labels = sorted(set(chosen["winners"].values()) | {"h252"}) + list(POLICIES)
    freeze(OUT/"seal.json", dict(policies=labels, navs=NAVS, draws=DRAW, terrain=digest(load_pool(MAP)),
                                 sources=sources(), selected=chosen["winners"]))
    return labels


def arm_job(arg):
    from .slot_mission import Transfer, evaluate
    from .slot_forkfit import load_policy as fork
    from .slot_residual import load_policy as residual

    label, nav, draw = arg
    path = OUT / "episodes" / f"{label}_{nav}_{draw}.csv"
    if path.is_file():
        return
    if label.startswith("h"):
        spec = hand.bank()[int(label[1:])]
        policy, mode = hand.HandPolicy(spec), spec["bit_mode"]
    else:
        policy = Transfer() if label == "transfer" else residual() if label == "residual" else fork()
        mode = POLICIES[label]
    rates = json.loads(RATES.read_text())["probabilities"] if mode == "resampled" else None
    rows = evaluate(load_pool(MAP), policy, navigator_seed=nav, draw=draw, bit_mode=mode, bit_rates=rates)
    write_csv(path, rows)


def run(workers):
    labels = seal()
    tasks=[(p, n, d) for p in labels for n in NAVS for d in DRAW]
    with ProcessPoolExecutor(workers, initializer=hand._worker_setup) as ex:
        for i, _ in enumerate(ex.map(arm_job, tasks), 1):
            if i % 40 == 0 or i == len(tasks):
                print(f"Guard groups {i}/{len(tasks)}", flush=True)


def analyze(verify_only=False):
    frozen = json.loads((OUT/"seal.json").read_text())
    if frozen["sources"] != sources():
        raise ValueError("Guard sealing hashes changed")
    meta = json.loads((OUT/"maps.json").read_text())
    grids = load_pool(MAP)
    ids = [digest(g) for g in grids]
    old, source_terrains = history()
    if ids != meta["ids"] or digest(grids) != frozen["terrain"] or not old.isdisjoint(ids):
        raise ValueError("Invalid guard terrain identities")
    selection = json.loads((OUT/"selection.json").read_text())
    if any(file_sha(OUT/k) != v for k, v in selection["evidence"].items()):
        raise ValueError("Modified validation evidence")
    screen_scores, sig = candidate_scores(read_csv(OUT/"screen_episodes.csv"), SCREEN, "screen")
    ranks, _ = candidate_scores(read_csv(OUT/"final_episodes.csv"), FINAL, "final")
    if (len(screen_scores) != 313 or shortlist(screen_scores, sig) != selection["finalists"]
            or {k: hand.ranking(ranks,k)[0]["id"] for k in hand.RANK} != frozen["selected"]):
        raise ValueError("Failed to reproduce guard finalist roster or winners")
    arrays, summary, raw_hashes = {}, [], {}
    for label in frozen["policies"]:
        values = np.empty((len(NAVS), len(DRAW), N, len(FIELDS)), float)
        for i, nav in enumerate(NAVS):
            for j, draw in enumerate(DRAW):
                path = OUT/"episodes"/f"{label}_{nav}_{draw}.csv"
                rows = read_csv(path)
                raw_hashes[path.name] = file_sha(path)
                if (len(rows) != N or [r["map_hash"] for r in rows] != ids or
                   any(int(r["draw"]) != draw or int(r["map"]) != z for z,r in enumerate(rows))):
                    raise ValueError("Mismatch in pair identities")
                for r in rows:
                    a, b, p, q = [int(r[k]) for k in ("unique_cells", "target", "unique_pois", "total_pois")]
                    if (not 0 <= p <= a <= b or not p <= q or int(float(r["sends"])) > 64
                       or not np.allclose([a/b, p/q, .5*(a/b+p/q)],
                                          [float(r[k]) for k in ("coverage", "poi_coverage", "objective")])):
                        raise ValueError("Invalid lander receipts")
                values[i,j] = [[float(r[k]) for k in FIELDS] for r in rows]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite guard output")
        arrays[label] = values.mean(axis=1)
        summary.append(dict(policy=label, **dict(zip(FIELDS, values.mean(axis=(0,1,2))))))
    targets = set(frozen["selected"].values()) | {"h252"}
    pairs = [(a,b) for a in ("fork", "transfer", "residual") for b in sorted(targets)]
    pairs += [("fork", "fork_silence"), ("fork", "fork_resampled")]
    pairs += [(b, "h252") for b in sorted(targets) if b != "h252"]
    rng = np.random.default_rng(811731)
    wn = rng.multinomial(len(NAVS), np.ones(len(NAVS))/len(NAVS), size=10000).T / len(NAVS)
    wm = rng.multinomial(N, np.ones(N)/N, size=10000).T / N
    effects, per_nav = [], []
    for a,b in pairs:
        for metric in EFFECT:
            k = FIELDS.index(metric)
            unit = "percentage points" if metric in ("coverage","poi_coverage","objective") else "count"
            scale = 100 if unit == "percentage points" else 1
            diff = (arrays[a][:,:,k]-arrays[b][:,:,k])*scale
            boot = np.sum((diff@wm)*wn, axis=0)
            l975,l95,h95,h975 = np.percentile(boot,[1.25,2.5,97.5,98.75])
            effects.append(dict(a=a,b=b,metric=metric,unit=unit,mean=diff.mean(),
                                low95=l95,high95=h95,low975=l975,high975=h975,
                                positive_navigators=int((diff.mean(axis=1)>0).sum())))
            per_nav.extend(dict(a=a,b=b,metric=metric,navigator=nav,mean=mu)
                           for nav,mu in zip(NAVS,diff.mean(axis=1)))
    files = {"means":summary,"contrasts":effects,"per_navigator":per_nav}
    for stem, rows in files.items():
        out = OUT/(stem+".csv")
        if verify_only:
            saved = read_csv(out)
            if len(saved)!=len(rows):
                raise ValueError("Wrong summary length")
            for old_row,new in zip(saved, rows):
                for k,v in new.items():
                    if isinstance(v,str):
                        if old_row[k]!=v:
                            raise ValueError(f"Comparison label mismatch {stem}")
                    elif not np.isclose(float(old_row[k]),v,atol=1.e-10,rtol=1.e-10):
                        raise ValueError(f"Comparison numerical mismatch {stem}")
        else:
            write_csv(out, rows)
    audit=dict(raw=raw_hashes, outputs={stem:file_sha(OUT/(stem+".csv")) for stem in files},
               map_ids=N, navigators=len(NAVS), draws=len(DRAW), arms=len(arrays),
               complete_episodes=len(arrays)*len(NAVS)*len(DRAW)*N)
    freeze(OUT/"audit.json", audit)
    evidence = dict(guard_pool=meta["raw"], overlapping_maps=0, unique_guard_maps=N,
                    historical_terrain_files={p: file_sha(p) for p in source_terrains})
    hand._write(OUT/"terrain_disjoint.json", evidence)
    print(f"Verified {audit['complete_episodes']} paired guard episodes; compared {len(source_terrains)} archived terrain files", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("all","protocol","select","seal","run","analyze","verify"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("Use 1 to 8 workers")
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name]="1"
    if args.stage in ("all","protocol"):
        make_protocol()
    if args.stage in ("all","select"):
        select(args.workers)
    if args.stage in ("all","seal"):
        seal()
    if args.stage in ("all","run"):
        run(args.workers)
    if args.stage in ("all","analyze","verify"):
        analyze(args.stage == "verify")


if __name__ == "__main__":
    main()
