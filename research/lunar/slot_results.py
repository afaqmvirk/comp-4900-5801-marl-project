"""Analyze actual lander receipts, retaining map, radio-fit and navigator pairings."""
import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from .decision_experiment import file_sha
from .evaluate import write_csv
from .maps import digest, load_pool
from .slot_maps import ROOT as DATA, SPLITS, DRAWS, historical
from .slot_study import FAMILIES, MOTIONS, ROOT, matrix, pool

KEYS=("unique_cells","unique_pois","coverage","poi_coverage","objective","coverage_auc","sends",
      "contested","empty_slots","relay_cells","requester_wins","bit_one","useful_send_fraction")
MAIN=KEYS[:4]


@lru_cache(maxsize=20)
def weights(p,n,m):
    rng=np.random.default_rng(712491)
    def plan(k):
        return rng.multinomial(k,np.full(k,1/k),size=10000).T/k
    return plan(p),plan(n),plan(m)


def interval(data):
    p,n,m=data.shape
    wp,wn,wm=weights(p,n,m)
    boot=np.sum(np.sum((data@wm)*wn[None,:,:],axis=1)*wp,axis=0)
    tails=np.percentile(boot,[.3125,1.25,2.5,97.5,98.75,99.6875])
    return dict(mean=float(data.mean()),low95=tails[2],high95=tails[3],low975=tails[1],high975=tails[4],
                low99375=tails[0],high99375=tails[5],radio_fits=p,navigators=n,maps=m,
                positive_navigator_means=int((data.mean((0,2))>0).sum()),
                positive_radio_fit_means=int((data.mean((1,2))>0).sum()))


def read_arm(arg,ids):
    path=ROOT/"episodes"/arg.relative
    with path.open(newline="") as file:
        rows=list(csv.DictReader(file))
    if [(r["map_hash"],int(r["map"]),int(r["draw"])) for r in rows]!=list(zip(ids,range(len(ids)),[arg.draw]*len(ids))):
        raise ValueError(f"Terrain or draw mismatch in {path}")
    for r in rows:
        a,b=int(r["unique_cells"]),int(r["unique_pois"])
        if not (0<=b<=a<=int(r["target"]) and b<=int(r["total_pois"])
                and abs(a/int(r["target"])-float(r["coverage"]))<1.e-10
                and abs(b/int(r["total_pois"])-float(r["poi_coverage"]))<1.e-10
                and abs(.5*(float(r["coverage"])+float(r["poi_coverage"]))-float(r["objective"]))<1.e-10
                and float(r["sends"])<=512//arg.period):
            raise ValueError(f"Invalid endpoint at {path} map {r['map']}")
    values=np.array([[float(r[k]) for k in KEYS] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite endpoint {path}")
    return values,file_sha(path)


def derive(cohort):
    frozen=json.loads((ROOT/"seals"/f"{cohort}.json").read_text())
    roster=matrix(cohort)
    if [a.relative.as_posix() for a in roster]!=frozen["arms"]:
        raise ValueError("Confirmation roster changed")
    for name,sha in frozen["inputs"].items():
        if file_sha(name)!=sha:
            raise ValueError(f"Changed fitting or simulator evidence: {name}")
    manifest=json.loads((DATA/"manifest.json").read_text())
    ids=manifest[cohort]["ids"]
    if ids!=[digest(g) for g in pool(cohort)]:
        raise ValueError("Terrain ID list changed")
    all_ids=[i for v in manifest.values() for i in v["ids"]]
    if len(set(all_ids))!=480 or not historical().isdisjoint(all_ids):
        raise ValueError("Duplicate held-out terrain")
    groups=defaultdict(dict)
    hashes={}
    for arg in roster:
        val,sha=read_arm(arg,ids)
        hashes[arg.relative.as_posix()]=sha
        key=(arg.period,arg.movement,arg.radio,arg.bit)
        groups[key][arg.fit,arg.nav,arg.draw]=val
    summary=[]; differences=[]; per_nav=[]; arrays={}
    for key,runs in groups.items():
        p,motion,radio,bit=key
        fits=sorted({a[0] for a in runs}); navs=sorted({a[1] for a in runs})
        x=np.array([[np.mean([runs[f,n,d] for d in DRAWS[cohort]],axis=0) for n in navs] for f in fits])
        if len(runs)!=len(fits)*len(navs)*len(DRAWS[cohort]):
            raise ValueError("Incomplete crossed confirmation panel")
        arrays[key]=x
        for j,k in enumerate(KEYS):
            summary.append(dict(period=p,movement=motion,radio=radio,bit=bit,metric=k,
                                mean=float(x[...,j].mean()),radio_fits=len(fits),navigators=len(navs),maps=len(ids)))
    def contrast(label,a,b,level):
        if a not in arrays or b not in arrays:
            raise ValueError(f"Missing arm {a} or {b}")
        left,right=arrays[a],arrays[b]
        if level=="message" and a[2]=="cem":
            left=left[:1]
        diff=left-right
        for j,k in enumerate(MAIN):
            stats=interval(diff[...,j])
            differences.append(dict(period=a[0],contrast=label,metric=k,group=level,**stats))
            for n,delta in enumerate(diff[...,j].mean((0,2))):
                per_nav.append(dict(period=a[0],contrast=label,metric=k,navigator_seed=101*(n+1),mean=delta))
    if cohort=="motion":
        for radio in ("hand","transfer"):
            for m,base in (("trained","compressed"),("retuned","trained"),("hybrid","trained"),
                           ("hybrid","fixed_mix"),("hybrid","hand_nav"),("retuned","fixed_mix"),
                           ("retuned","hand_nav"),("fixed_mix","trained"),("hand_nav","trained")):
                contrast(f"{m}_minus_{base}_with_{radio}",(8,m,radio,"true"),(8,base,radio,"true"),"navigation")
        for m in MOTIONS:
            contrast(f"transfer_minus_hand_with_{m}",(8,m,"transfer","true"),(8,m,"hand","true"),"radio")
    else:
        for p in sorted({k[0] for k in arrays}):
            for alg in (*FAMILIES,"coin","tdma"):
                a=(p,"trained",alg,"coin" if alg=="coin" else "true")
                contrast(f"{alg}_minus_hand",a,(p,"trained","hand","true"),"radio")
                if alg in FAMILIES and cohort=="radio":
                    for bit in ("silence","resampled"):
                        contrast(f"{alg}_true_minus_{bit}",a,(p,"trained",alg,bit),"message")
    return summary,differences,per_nav,hashes


def export(cohort,write):
    summ,comp,seeds,hashes=derive(cohort)
    dest=ROOT/"analysis"/cohort
    for name,rows in (("means",summ),("contrasts",comp),("navigators",seeds)):
        path=dest/f"{name}.csv"
        if write:
            write_csv(path,rows)
        else:
            with path.open(newline="") as f:
                saved=list(csv.DictReader(f))
            if len(saved)!=len(rows):
                raise ValueError(f"Different summary size {path}")
            for old,new in zip(saved,rows):
                for k,v in new.items():
                    if isinstance(v,(int,float,np.number)):
                        if not np.isclose(float(old[k]),v,rtol=1e-10,atol=1e-9):
                            raise ValueError(f"Summary mismatch in {path}: {k}")
                    elif old[k]!=v:
                        raise ValueError(f"Changed summary labels in {path}")
    index=dict(raw_sha256=hashes,maps=SPLITS[cohort][1],rows=len(hashes)*SPLITS[cohort][1],
               seal=file_sha(ROOT/"seals"/f"{cohort}.json"))
    path=dest/"verified.json"
    if write:
        path.write_text(json.dumps(index,indent=2)+"\n")
    elif index!=json.loads(path.read_text()):
        raise ValueError(f"Changed release inventory {cohort}")
    print(cohort,len(hashes),"groups,",index["rows"],"mission rows verified",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--cohorts",nargs="+",choices=SPLITS,default=list(SPLITS))
    args=ap.parse_args()
    for c in args.cohorts:
        export(c,args.write)


if __name__=="__main__":
    main()
