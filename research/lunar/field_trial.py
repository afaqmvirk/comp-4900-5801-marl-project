"""Choose and independently confirm a private-sensor, obstacle-adaptive rover team."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .decision_experiment import file_sha
from .evaluate import write_csv
from .maps import digest, load_pool, make_map
from .ship_maps import historical_hashes
from .ship_mission import ROOT, load_motor, load_radio, missions, read, save
from .ship_tournament import stochastic, split_arm

OUT = ROOT / "field"
SUITES = {"nominal": (.15, 192, 768), "dense": (.25, 160, 256), "sparse": (.08, 96, 128)}
RATIOS = {"nominal": .45, "dense": .40, "sparse": .15}
MOTORS = ["adaptive-selected","adaptive-learned","adaptive-hand","adaptive-fixed_dense","adaptive-original",
          "gate-dense_hand","gate-wide","gate-learned",
          "dense-selected","dense-dense","dense-strong_static","dense-static","planner-structured","roles-hand"]
HAND_RADIOS = ["hand","h063","overlap-hand","sweep-radio-hand"]
RADIOS = HAND_RADIOS + ["residual","transfer"]
DRAWS = (817001,817023)
METRICS = ["unique_cells","unique_pois","coverage","poi_coverage","coverage_auc"]


def objects(arm):
    motor, radio = split_arm(arm)
    if motor.startswith("adaptive-"):
        from .ship_adaptive import load_motor as adaptive
        model=adaptive(motor.removeprefix("adaptive-"))
    elif motor=="gate-dense_hand":
        from .field_hybrid import load_motor as hybrid
        model=hybrid("selected")
    elif motor=="gate-wide":
        from .field_hybrid_wide import load_motor as hybrid_wide
        model=hybrid_wide("selected")
    elif motor in ("gate-learned","gate-shuffled"):
        from .field_hybrid_wide import load_motor as wide
        from .ship_adaptive import AdaptiveMotor,OUT as specialist_dir
        selected=read(specialist_dir/"selected.json")
        family="learned" if motor=="gate-learned" else "sham"
        mode,gate=selected["gates"]["always"]
        model=wide("selected")
        # Keep the same personal switch and nominal navigator; exchange only the dense expert.
        model.hand=AdaptiveMotor(selected["policies"][family]["settings"],gate,mode=mode)
    elif motor.startswith("dense-"):
        from .ship_dense_hand import load_motor as dense_hand
        model=dense_hand(motor.removeprefix("dense-"))
    else:
        model=load_motor(motor)
    return model,load_radio(radio)


def pool_path(suite,development):
    return OUT/"pools"/(f"{'dev_' if development else ''}{suite}.npz")


def prepare():
    used=historical_hashes()
    for p in (ROOT/"pools").glob("*.npz"):
        used.update(digest(g) for g in load_pool(p))
    cohorts={**SUITES,"guard":(.15,768,0)}
    for j,(suite,(density,n_dev,n_test)) in enumerate(cohorts.items()):
        for dev,count in ((True,n_dev),(False,n_test)):
            if count==0:
                continue
            path=pool_path(suite,dev)
            seed=(341011 if dev else 351011)+10*j
            if not path.exists():
                rng=np.random.default_rng(np.random.SeedSequence([58014900,seed]))
                grids=[]
                while len(grids)<count:
                    g,_=make_map(rng,64,density)
                    if g is not None:grids.append(g)
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,maps=grids)
            grids=load_pool(path)
            ids=[digest(g) for g in grids]
            if len(set(ids))!=count or set(ids)&used:raise ValueError(f"Unexpected terrain overlap in {path}")
            meta=dict(seed=seed,density=density,count=count,ids=ids)
            record=path.with_suffix(".json")
            if record.exists():
                if read(record)!=meta:raise ValueError(f"Invalid pool {path}")
            else:
                save(record,meta)
            used.update(ids)


@lru_cache(maxsize=6)
def maps(suite,dev):
    p=pool_path(suite,dev)
    g=load_pool(p)
    if [digest(m) for m in g]!=read(p.with_suffix(".json"))["ids"]:raise ValueError(str(p))
    return g


def run(job):
    dev,suite,label,arm,draw=job
    folder=OUT/("development" if dev else "episodes")/suite/label
    dst=folder/f"{draw}.csv"
    if not dst.is_file():
        motor,radio=objects(arm)
        rows=missions(maps(suite,dev),motor,radio,draw=draw)
        write_csv(dst,[dict(team=arm,**r) for r in rows])


def draws_for(arm):
    return DRAWS if stochastic(split_arm(arm)[0]) else DRAWS[:1]


def jobs_for(dev,roster):
    for suite in ([*SUITES,"guard"] if dev else SUITES):
        for label,arm in roster.items():
            for draw in draws_for(arm):
                yield dev,suite,label,arm,draw


def execute(dev,roster,workers):
    with ProcessPoolExecutor(workers) as ex:list(ex.map(run,jobs_for(dev,roster)))


def candidates():
    options=[m+"+"+r for m in MOTORS for r in RADIOS]
    return {a:a for a in options}


def values(rows):
    return np.array([[float(r[k]) for k in METRICS] for r in rows])


def rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))


def select():
    options=candidates()
    reports=[]
    data={}
    for arm in options:
        data[arm]={}
        for s in SUITES:
            a=values(rows(OUT/"development"/s/arm/f"{DRAWS[0]}.csv"))
            data[arm][s]=a[:,2:4].mean(0)
        combined=sum(w*data[arm][s].mean() for s,w in RATIOS.items())
        reports.append(dict(arm=arm,score=combined,**{f"{s}_{e}":v for s in SUITES
                            for e,v in zip(("terrain","poi"),data[arm][s])}))
    old="adaptive-original+residual"
    origin=data[old]["nominal"]
    order=sorted(reports,key=lambda x:-x["score"])
    guard={}
    guard_ids=read(pool_path("guard",True).with_suffix(".json"))["ids"]
    for arm in options:
        rr=rows(OUT/"development"/"guard"/arm/f"{DRAWS[0]}.csv")
        if [r["map_hash"] for r in rr]!=guard_ids:
            raise ValueError("Unpaired development guard")
        guard[arm]=values(rr)[:,2:4]
    differences=np.column_stack([guard[item["arm"]]-guard[old] for item in order])
    bounds=np.percentile(bootstrap(len(guard_ids))@differences,1.25,axis=0).reshape(-1,2)
    for item,lower in zip(order,bounds):
        item["guard_terrain_low"],item["guard_poi_low"]=lower
        item["eligible"]=bool(np.all(data[item["arm"]]["nominal"]>=origin-.0025) and np.all(lower>-.0025))
    release=next(r["arm"] for r in order if r["eligible"])
    hand=[r["arm"] for r in order if r["arm"] in {m+"+"+h for h in HAND_RADIOS
                                                  for m in ("dense-selected","dense-dense","dense-strong_static","dense-static","planner-structured")}]
    best_by_suite={s:max(hand,key=lambda a:data[a][s].mean()) for s in SUITES}
    m,r=split_arm(release)
    matched_hand=[item["arm"] for item in order if item["arm"] in {m+"+"+h for h in HAND_RADIOS}]
    roster=dict(release=release,previous="roles-learned+residual",historical="fixed_mix-202+h063",
                historical_science="fixed_mix-404+h063",geographic_hand="planner-structured+hand",
                field_hand=hand[0],matched_hand_radio=matched_hand[0],
                nominal_hand_radio=max(matched_hand,key=lambda a:data[a]["nominal"].mean()),transferred_one_bit=m+"+transfer",
                mapping_tuned_radio=m+"+residual",
                shared_expert="adaptive-original+"+r,dense_expert="adaptive-fixed_dense+"+r,
                hand_expert="adaptive-hand+"+r,learned_expert="adaptive-learned+"+r,sham_expert="adaptive-sham+"+r,
                gated_engineered="gate-dense_hand+"+r,gated_wide="gate-wide+"+r,
                gated_trained="gate-learned+"+r,gated_shuffled="gate-shuffled+"+r,
                common_sham="planner-sham+"+r,role_sham="roles-sham+"+r)
    roster.update({f"best_hand_{s}":a for s,a in best_by_suite.items()})
    write_csv(OUT/"standings.csv",order)
    save(OUT/"roster.json",roster)
    print("Winning deployment:",release, "Strongest mixed hand:",hand[0],flush=True)


def seal():
    from .ship_confirm import sealed
    sealed()
    prepare()
    all_fields={digest(g) for s in SUITES for d in (True,False) for g in maps(s,d)}
    all_fields.update(digest(g) for g in maps("guard",True))
    specialist=set()
    for folder in ("adaptive","dense_hand","field_hybrid","field_hybrid_wide"):
        for p in (ROOT/folder).rglob("*.npz"):
            with np.load(p,allow_pickle=False) as z:
                if "maps" in z and z["maps"].ndim==3 and z["maps"].shape[1:]==(64,64):
                    specialist.update(digest(g) for g in z["maps"])
    if not specialist or specialist&all_fields:raise ValueError("Missing or overlapping specialist training terrains")
    files=[Path("FIELD_PROTOCOL.md"),Path(__file__).resolve().relative_to(Path.cwd()),OUT/"roster.json",
           OUT/"standings.csv",ROOT/"confirmation/seal.json"]
    for folder in ("adaptive","dense_hand","field_hybrid","field_hybrid_wide"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in (".json",".csv",".npz",".sha256"))
    for prefix in ("ship_adapt","ship_dense","field_hybrid"):
        files.extend(Path("lunar").glob(prefix+"*.py"))
        files.extend(Path("native").glob(prefix+"*"))
    files.extend((OUT/"pools").glob("*"))
    evidence=dict(roster=read(OUT/"roster.json"),distinct_specialist_terrains=len(specialist),
                  files={p.as_posix():file_sha(p) for p in sorted(set(files))})
    p=OUT/"seal.json"
    if p.exists() and read(p)!=evidence:raise ValueError("Field roster is already locked")
    save(p,evidence)


def sealed():
    from .ship_confirm import sealed as check_prior
    check_prior()
    info=read(OUT/"seal.json")
    if info["roster"]!=read(OUT/"roster.json"):raise ValueError("Changed roster")
    for p,h in info["files"].items():
        if file_sha(p)!=h:raise ValueError(f"Changed field input: {p}")
    return info["roster"]


@lru_cache(maxsize=3)
def bootstrap(n):
    rng=np.random.default_rng(362017)
    return rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)/n


def analyze(verify):
    roster=sealed()
    means=[]; effects=[]; inventory={}; observed={}
    for s in SUITES:
        g=maps(s,False)
        ids=[digest(m) for m in g]
        den=np.array([[(m!=1).sum()-4,(m==2).sum()] for m in g])
        end={}
        for label,arm in roster.items():
            draws=[]
            for d in draws_for(arm):
                p=OUT/"episodes"/s/label/f"{d}.csv"
                rr=rows(p)
                if [(int(r["map"]),r["map_hash"],int(r["draw"]),r["team"]) for r in rr]!=list(zip(range(len(g)),ids,[d]*len(g),[arm]*len(g))):
                    raise ValueError(f"Invalid paired receipt IDs: {p}")
                np.testing.assert_array_equal(den,[[int(r["target"]),int(r["total_pois"])] for r in rr])
                arr=values(rr)
                np.testing.assert_allclose(arr[:,:2]/den,arr[:,2:4],atol=1e-12,rtol=0)
                sends=np.array([int(r["sends"]) for r in rr])
                if (not np.isfinite(arr).all() or (arr<0).any() or (arr[:,:2]>den).any()
                        or (sends<0).any() or (sends>64).any()):
                    raise ValueError("Invalid physical receipts")
                draws.append(arr)
                inventory[p.as_posix()]=file_sha(p)
            x=np.mean(draws,axis=0);end[label]=x
            means.append(dict(suite=s,team=label,arm=arm,maps=len(x),draws=len(draws),
                              **dict(zip(METRICS,x.mean(0).tolist())),
                              both90=np.mean([np.mean((a[:,2]>=.9)&(a[:,3]>=.9)) for a in draws])))
        pairs=[("release",b) for b in roster if b!="release"]
        pairs+= [("learned_expert","sham_expert"),("learned_expert","hand_expert"),
                 ("gated_trained","gated_shuffled"),("gated_trained","gated_wide"),
                 ("transferred_one_bit","matched_hand_radio"),("mapping_tuned_radio","matched_hand_radio")]
        for a,b in pairs:
            diff=end[a]-end[b]
            limits=np.percentile(bootstrap(len(g))@diff,[1.25,98.75],axis=0)
            for j,key in enumerate(METRICS):
                row=dict(suite=s,team=a,opponent=b,metric=key,difference=diff[:,j].mean(),
                         low975=limits[0,j],high975=limits[1,j],won=int((diff[:,j]>0).sum()),
                         tied=int((diff[:,j]==0).sum()),maps=len(g))
                effects.append(row);observed[s,a,b,key]=row
    passes={s:all(observed[s,"release","previous",k]["low975"]>limit for k in ("coverage","poi_coverage"))
            for s,limit in (("nominal",-.0025),("dense",0.))}
    decision=dict(promoted=all(passes.values()),criteria=passes,roster_hash=file_sha(OUT/"seal.json"),
                  distinct_test_maps=sum(v[2] for v in SUITES.values()),files=inventory)
    for name,table in (("means",means),("effects",effects)):
        p=OUT/f"{name}.csv"
        if verify:
            old=rows(p)
            if len(old)!=len(table):raise ValueError("Missing aggregate rows")
            for prev,new in zip(old,table):
                for k,v in new.items():
                    if isinstance(v,str):
                        if prev[k]!=v:raise ValueError("Changed result label")
                    else:np.testing.assert_allclose(float(prev[k]),v,rtol=1e-11,atol=1e-9)
        else:write_csv(p,table)
    p=OUT/"decision.json"
    if verify:
        if read(p)!=decision:raise ValueError("Changed release decision")
    else:save(p,decision)
    print("Checked",decision["distinct_test_maps"],"fresh terrains; promotion =",decision["promoted"],passes,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("pools","race","select","seal","run","analyze","verify"))
    ap.add_argument("--workers",default=7,type=int)
    args=ap.parse_args()
    if args.stage=="pools":prepare()
    elif args.stage=="race":execute(True,candidates(),args.workers)
    elif args.stage=="select":select()
    elif args.stage=="seal":seal()
    elif args.stage=="run":execute(False,sealed(),args.workers)
    else:analyze(args.stage=="verify")


if __name__=="__main__":main()
