"""Secondary replication summary of the identical fork radio in two held-out cohorts."""
import argparse
import csv
import numpy as np
from .decision_experiment import PRIMITIVE
from .evaluate import write_csv
from .slot_study import Arm
from .slot_mission import ROOT

METRICS=("unique_cells","unique_pois","coverage","poi_coverage")
ARMS=("true","silence","resampled","hand")
OUT=ROOT/"analysis"/"replication.csv"


def arm_path(cohort,mode,nav,draw):
    if cohort=="radio":
        rule, bit=("hand","true") if mode=="hand" else ("fork",mode)
        a=Arm("radio","trained",rule,0,nav,8,draw,bit)
        return ROOT/"episodes"/a.relative
    name={"true":"fork","silence":"fork_silence","resampled":"fork_resampled","hand":"h252"}[mode]
    return ROOT/"guard"/"episodes"/f"{name}_{nav}_{draw}.csv"


def cohort_data(cohort,draws):
    complete=[]; ids=None
    for mode in ARMS:
        over_nav=[]
        for nav in PRIMITIVE:
            over_draw=[]
            for draw in draws:
                with arm_path(cohort,mode,nav,draw).open(newline="") as f:
                    rows=list(csv.DictReader(f))
                observed=[row["map_hash"] for row in rows]
                if ids is None:
                    ids=observed
                if observed!=ids or len(set(observed))!=192:
                    raise ValueError("Terrain pairing differs")
                over_draw.append([[float(row[k]) for k in METRICS] for row in rows])
            over_nav.append(np.mean(over_draw,axis=0))
        complete.append(over_nav)
    return np.array(complete),set(ids)


def calculate():
    left,a=cohort_data("radio",(721301,721319))
    right,b=cohort_data("guard",(931771,931789))
    if not a.isdisjoint(b):
        raise ValueError("Replications share test terrains")
    rng=np.random.default_rng(710331)
    def resample(size):
        return rng.multinomial(size,np.full(size,1/size),size=30000).T/size
    nav=resample(len(PRIMITIVE))
    maps=[resample(192),resample(192)]
    out=[]
    for arm in range(1,len(ARMS)):
        for k,metric in enumerate(METRICS):
            diffs=[p[0,:,:,k]-p[arm,:,:,k] for p in (left,right)]
            strata=[d@w for d,w in zip(diffs,maps)]
            boot=(nav*.5*(strata[0]+strata[1])).sum(0)
            lows=np.percentile(boot,[100*.05/12,1.25,98.75,100*(1-.05/12)])
            navigator_means=np.mean(diffs,axis=(0,2))
            out.append(dict(contrast="fork_minus_"+ARMS[arm],metric=metric,mean=np.mean(diffs),
                            low99167=lows[0],high99167=lows[3],low975=lows[1],high975=lows[2],
                            maps=384,navigators=len(PRIMITIVE),
                            positive_navigator_means=int(np.count_nonzero(navigator_means>0))))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    rows=calculate()
    if args.write:
        write_csv(OUT,rows)
    else:
        with OUT.open(newline="") as f:
            saved=list(csv.DictReader(f))
        assert len(saved)==len(rows)
        for actual,reference in zip(saved,rows):
            for k,v in reference.items():
                if isinstance(v,str):
                    assert actual[k]==v
                else:
                    np.testing.assert_allclose(float(actual[k]),v,rtol=1.e-10,atol=1.e-9)
    print("Checked 384 matched maps across two independent draws of terrain and the same ten navigators")


if __name__=="__main__":
    main()
