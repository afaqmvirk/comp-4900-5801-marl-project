"""Independent raw confirmation arithmetic, public dispatch and physical spot checks."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from lunar.decision_experiment import file_sha
from lunar.maps import digest, load_pool
from lunar.mission import capture
from lunar.slot_env import verify_slot_trace
from lunar.slot_receipts import SensedMaps


DEST=Path(__file__).resolve().parent
CONF=DEST.parent/"confirmation"
SUITES=("nominal","sparse","dense")
TEAMS=("historical","release")
SIZES=(768,128,128)
KEYS=("unique_cells","unique_pois","coverage","poi_coverage","coverage_auc","seen","overlap",
      "sends","relay_cells","complete","objective")
read=lambda p:json.loads(p.read_text())


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def public_team(spec,grid):
    if spec["kind"]=="fixed":
        return spec["arms"][0]
    (y,x),=np.argwhere(grid==3)
    launch=(x/(len(grid)-1),y/(len(grid)-1))
    weights=[math.exp(-sum((a-b)**2 for a,b in zip(launch,site))/(2*spec["length"]**2))
             for site in spec["sites"]]
    values=[(sum(w*adv[j] for w,adv in zip(weights,spec["advantages"]))+
              spec["prior"]*sum(adv[j] for adv in spec["advantages"])/len(weights)) /
            (sum(weights)+spec["prior"]) for j in range(len(spec["arms"]))]
    return spec["arms"][max(range(len(values)),key=values.__getitem__)]


def spot(grid,i,draw,expected):
    trace=capture(grid,expected["team"],draw,i)
    native=verify_slot_trace(trace)
    model=SensedMaps(trace)
    for frame in trace["frames"]:
        direct,peer=model.sense(frame)
        for tx,a in enumerate(frame["actions"]):
            if a==3:
                model.send(tx,frame["t"],direct,peer)
        assert frame["cells"]==len(model.lander_map & model.targets)
        assert frame["points"]==len(model.lander_map & model.pois)
    for k in trace["final_metrics"]:
        np.testing.assert_allclose(native[k],float(expected[k]),rtol=0,atol=1e-9)
    point=len(model.lander_map & model.pois)
    count=len(model.lander_map & model.targets)
    assert (count,point)==(int(expected["unique_cells"]),int(expected["unique_pois"]))
    return trace,dict(map=i,draw=draw,arm=expected["team"],map_hash=digest(grid),cells=count,pois=point,
                      ticks=len(trace["frames"]),verified_metrics=native)


def interval(d):
    rng=np.random.default_rng(974017)
    p=np.full(len(d),1/len(d))
    equivalent=[]
    for _ in range(40):
        counts=rng.multinomial(len(d),p,size=500)
        equivalent.append((counts@d)/len(d))
    return np.percentile(np.concatenate(equivalent),[1.25,98.75],axis=0)


def blinded_layout(spec):
    """Change remote ground truth without changing public launch or any sensed local input."""
    from lunar.ship_mission import load_motor,load_radio
    from lunar.slot_env import SlotEnv
    from lunar.slot_mission import slot_inputs

    grids=np.zeros((2,64,64),np.uint8)
    grids[:,32,32]=3
    grids[1,:6,:6]=1
    grids[1,-5:,-5:]=2
    arm=public_team(spec,grids[0])
    assert arm==public_team(spec,grids[1])
    motor,radio=map(str,arm.split("+",1))
    controller,protocol=load_motor(motor),load_radio(radio)
    history=np.zeros((16,2,3))
    last=np.zeros((2,3),int)
    with SlotEnv(2) as env:
        env.reset(grids)
        for t in range(24):
            x,mask=env.local()
            np.testing.assert_array_equal(x[0],x[1])
            history[t%16]=x[:,:,81]
            if hasattr(protocol,"observe"):
                protocol.observe(env,x,t)
            commands=controller.motor(env,x,mask,np.full((2,3),.25357))
            np.testing.assert_array_equal(commands[0],commands[1])
            grant=np.zeros(2,int)
            if (t+1)%8==0:
                s=env.slot()
                a,b=int(s["requester"][0]),int(s["holder"][0])
                v=slot_inputs(s,x,history.sum(axis=0)/min(16,t+1),last,t,512)
                np.testing.assert_array_equal(v[0],v[1])
                ctx=np.zeros(2,int)
                bits=protocol.encode(ctx,v[:,a])
                grant=protocol.grant(ctx,v[:,b],bits)
                assert bits[0]==bits[1] and grant[0]==grant[1]
            env.step(commands,grant)
            for i,j in enumerate(env.audit()["last_sender"]):
                if j>=0:
                    last[i,j]=t+1
    return dict(arm=arm,ticks=24,changed_hidden_hazards=36,changed_hidden_pois=25)


def main():
    seal=read(CONF/"seal.json")
    assert seal["roster"]==read(CONF/"roster.json")
    for p,h in seal["files"].items():
        assert file_sha(p)==h,p
    means={(r["suite"],r["team"]):r for r in rows(CONF/"means.csv")}
    effects={(r["suite"],r["opponent"],r["metric"]):r for r in rows(CONF/"effects.csv")}
    out,matched,spots,raw=[],[],[],{}
    for suite,n in zip(SUITES,SIZES):
        path=DEST.parent/"pools"/(suite+".npz")
        grids=load_pool(path)
        assert len(grids)==n
        groups={}
        for team in TEAMS:
            spec=seal["roster"][team]
            stochastic=any(a.split("+")[0].startswith(("hybrid-","fixed_mix-")) for a in spec["arms"])
            draws=seal["draws"] if stochastic else seal["draws"][:1]
            matrices=[]
            for draw in draws:
                p=CONF/"episodes"/suite/team/f"{draw}.csv"
                raw[p.relative_to(CONF).as_posix()]=file_sha(p)
                sample=rows(p)
                assert len(sample)==n
                values=[]
                for i,(r,g) in enumerate(zip(sample,grids)):
                    assert (int(r["map"]),r["map_hash"],int(r["draw"]),r["team"])==(i,digest(g),draw,public_team(spec,g))
                    total=int((g!=1).sum())-4
                    points=int((g==2).sum())
                    a,b=int(r["unique_cells"]),int(r["unique_pois"])
                    assert (int(r["target"]),int(r["total_pois"]))==(total,points)
                    assert 0<=b<=a<=total and b<=points and 0<=float(r["sends"])<=64
                    np.testing.assert_allclose([a/total,b/points,.5*(a/total+b/points)],
                          [float(r[k]) for k in ("coverage","poi_coverage","objective")],atol=1e-12,rtol=0)
                    values.append([float(r[k]) for k in KEYS])
                matrices.append(values)
                if suite in ("nominal","dense") and draw==draws[0]:
                    i=37 if suite=="nominal" else 17
                    trace,receipt=spot(grids[i],i,draw,sample[i])
                    name=f"{suite}_{team}_{i}.json.gz"
                    blob=gzip.compress(json.dumps(trace,separators=(",",":")).encode(),mtime=0)
                    (DEST/name).write_bytes(blob)
                    spots.append(dict(suite=suite,team=team,trace=name,sha256=hashlib.sha256(blob).hexdigest(),**receipt))
            all_runs=np.array(matrices)
            groups[team]=all_runs.mean(axis=0)
            summary={k:float(np.mean(groups[team][:,j])) for j,k in enumerate(KEYS)}
            summary["both_at_least_90pct"]=float(np.logical_and(all_runs[:,:,2]>=.9,all_runs[:,:,3]>=.9).mean())
            summary["terrain_tenth_percentile"]=float(np.quantile(groups[team][:,2],.1))
            summary["science_tenth_percentile"]=float(np.quantile(groups[team][:,3],.1))
            for k,v in summary.items():
                np.testing.assert_allclose(v,float(means[suite,team][k]),atol=1e-9,rtol=0)
            out.append(dict(suite=suite,team=team,draws=draws,**summary))
        delta=groups["release"][:,:5]-groups["historical"][:,:5]
        lo,hi=interval(delta)
        for j,k in enumerate(KEYS[:5]):
            e=effects[suite,"historical",k]
            np.testing.assert_allclose([delta[:,j].mean(),lo[j],hi[j]],
                    [float(e[x]) for x in ("difference","low975","high975")],atol=1e-9,rtol=0)
            assert int(e["maps_won"])==int((delta[:,j]>0).sum()) and int(e["maps_tied"])==int((delta[:,j]==0).sum())
            matched.append(dict(suite=suite,metric=k,difference=float(delta[:,j].mean()),
                                low975=float(lo[j]),high975=float(hi[j]),won=int((delta[:,j]>0).sum())))
    result=dict(confirmation_seal=file_sha(CONF/"seal.json"),archived_files=raw,means=out,
                blinded_layout=blinded_layout(seal["roster"]["release"]),
                paired=matched,replays=spots,verified_physical_ticks=sum(r["ticks"] for r in spots))
    (DEST/"confirmed.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("Reconstructed 6 team/suite summaries, 15 paired intervals and",result["verified_physical_ticks"],"physical ticks")


if __name__=="__main__":
    main()
