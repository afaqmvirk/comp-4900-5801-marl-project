"""Independently reconstruct two non-demo field maps and test the deployed input boundary."""
import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from lunar import adaptive_mission as adaptive
from lunar.decision_experiment import file_sha
from lunar.maps import digest,load_pool
from lunar.mission import capture
from lunar.slot_env import SlotEnv, verify_slot_trace
from lunar.slot_mission import slot_inputs
from lunar.slot_receipts import SensedMaps
from lunar.replay_check import clear_segment,DIRECTIONS


OUT=Path(__file__).resolve().parent


def independent_trace(g,i,draw,team,make):
    motor,radio=make(team)
    samples=[]
    hybrid=[]
    packet_features={}
    class Observed:
        def motor(self,env,local,mask,u):
            command=motor.motor(env,local,mask,u)
            if hasattr(motor,"gate"):
                samples.append(motor.last[0].copy())
            if hasattr(motor,"use_hand"):
                hybrid.append(motor.use_hand[0].copy())
            t=round(float(local[0,0,72])*512)
            if (t+1)%8==0 and hasattr(radio,"extra"):
                packet_features[t]=radio.extra[0].copy()
            return command
    trace=capture(g,team,draw,i,motor_policy=Observed(),radio_policy=radio)
    phy=verify_slot_trace(trace)
    rebuilt=SensedMaps(trace)
    hazards={(int(x),int(y)) for y,x in np.argwhere(g==1)}
    domain={(x,y) for y in range(len(g)) for x in range(len(g))}
    hand=np.zeros(3,dtype=bool)
    certified=[set() for _ in range(3)]
    forwarded=[set() for _ in range(3)]
    heard=[[set() for _ in range(3)] for _ in range(3)]
    radio_checks=0
    for t,frame in enumerate(trace["frames"]):
        direct,peers=rebuilt.sense(frame)
        if hybrid:
            if t==int(motor.tick):
                for rover,known in enumerate(rebuilt.known):
                    hand[rover]=(len(known&hazards)+4.8)/(len(known)+32)>=motor.cutoff
            np.testing.assert_array_equal(hybrid[t],hand)
        if (t+1)%8==0:
            turn=(t+1)//8-1
            requester,holder=turn%3,(turn+1)%3
            if turn//3%2:
                requester,holder=holder,requester
            if packet_features:
                extra=[]
                for rover in range(3):
                    pending=(rebuilt.known[rover]&rebuilt.targets)-rebuilt.acked[rover]-certified[rover]
                    neighbor=set().union(*(pending-heard[rover][j] for j in range(3) if peers[rover][j]))
                    fresh=neighbor-forwarded[rover]
                    novel=pending-set().union(*heard[rover])
                    extra.append([v for cells in (pending,neighbor,fresh,novel)
                                  for v in (len(cells),len(cells&rebuilt.pois))])
                np.testing.assert_array_equal(extra,packet_features[t])
                radio.req,radio.holder=requester,holder
                radio.extra=np.array([extra])
            a=np.array([rebuilt.private(requester,t,direct,peers)])
            b=np.array([rebuilt.private(holder,t,direct,peers)])
            ctx=np.array([int(t>=256)])
            bit=radio.encode(ctx,a)
            grant=radio.grant(ctx,b,bit)
            assert [bit[0],grant[0]]==[frame["bit"],frame["grant"]]
            radio_checks+=1
        senders=[j for j,action in enumerate(frame["actions"]) if action==3]
        if len(senders)>1:
            raise ValueError("Shared data slot was exceeded")
        for source in senders:
            rebuilt.send(source,frame["t"],direct,peers)
            if packet_features:
                packet=rebuilt.known[source]
                if any(peers[source]):
                    forwarded[source].update(packet)
                for j,linked in enumerate(peers[source]):
                    if linked:
                        heard[j][source].update(packet)
                        unknown=domain-rebuilt.known[j]
                        if clear_segment(rebuilt.positions(frame)[source],rebuilt.lander,hazards|unknown):
                            certified[j].update(packet & rebuilt.targets)
                            assert certified[j]<=rebuilt.lander_map
        if (frame["cells"],frame["points"])!=(len(rebuilt.lander_map&rebuilt.targets),len(rebuilt.lander_map&rebuilt.pois)):
            raise ValueError("Independent POI or terrain receipt mismatch")
    privacy={}
    if samples:
        privacy=verify_private_switch(g,trace,samples,motor.gate)
    if hybrid:
        privacy.update(hybrid_rover_checks=3*len(hybrid),hybrid_hand_rovers=hand.tolist())
    return trace,dict(cells=len(rebuilt.lander_map&rebuilt.targets),pois=len(rebuilt.lander_map&rebuilt.pois),
                      private_radio_checks=radio_checks,extra_radio_features_checked=len(packet_features)*24,**privacy,**phy)


def verify_private_switch(grid,trace,samples,gate):
    """Use only each scout's own forward observations to reconstruct its switch."""
    side=len(grid)
    hazards={(int(x),int(y)) for y,x in np.argwhere(grid==1)}
    lander,=[(int(x),int(y)) for y,x in np.argwhere(grid==3)]
    initial={lander,*[(p%side,p//side) for p in trace["frames"][0]["pos"]]}
    seen=[set() for _ in range(3)]
    mode,minimum,threshold,streak,slope=map(int,gate)
    switched=[0 if mode==2 else -1]*3
    consecutive=[0]*3
    checks=0
    @lru_cache(maxsize=None)
    def visible(a,b):
        return clear_segment(a,b,hazards)
    for tick,(frame,observed) in enumerate(zip(trace["frames"],samples,strict=True)):
        for rover,(index,heading) in enumerate(zip(frame["pos"],frame["heading"])):
            x,y=index%side,index//side
            dx,dy=DIRECTIONS[heading]
            for front in range(5):
                for lateral in range(-front,front+1):
                    cell=x+front*dx-lateral*dy,y+front*dy+lateral*dx
                    if 0<=cell[0]<side and 0<=cell[1]<side and cell not in initial and visible((x,y),cell):
                        seen[rover].add(cell)
            if tick%8==0:
                count=len(seen[rover])
                obstacles=len(seen[rover]&hazards)
                if mode==1 and switched[rover]<0:
                    cutoff=700*threshold+slope*max(0,1100-count)
                    hit=count>0 and count>=minimum and 700000*obstacles>=cutoff*count
                    consecutive[rover]=consecutive[rover]+1 if hit else 0
                    if consecutive[rover]>=streak:
                        switched[rover]=tick
                np.testing.assert_array_equal(observed[rover],[count,obstacles,switched[rover]])
                checks+=1
    return dict(private_sensor_checks=checks,personal_switch_ticks=switched)


def hidden_layout(arm,make):
    grids=np.zeros((2,64,64),np.uint8)
    grids[:,32,32]=3
    grids[1,:6,:6]=1
    grids[1,59:,59:]=2
    history=np.zeros((16,2,3))
    last=np.zeros((2,3),int)
    motor,radio=make(arm)
    with SlotEnv(2) as env:
        env.reset(grids)
        for t in range(24):
            x,mask=env.local()
            np.testing.assert_array_equal(x[0],x[1])
            np.testing.assert_array_equal(mask[0],mask[1])
            if hasattr(radio,"observe"):
                radio.observe(env,x,t)
            motion=motor.motor(env,x,mask,np.full((2,3),.3107))
            np.testing.assert_array_equal(motion[0],motion[1])
            history[t%16]=x[:,:,81]
            grants=np.zeros(2,int)
            if (t+1)%8==0:
                s=env.slot()
                a,b=s["requester"][0],s["holder"][0]
                p=slot_inputs(s,x,history.sum(axis=0)/min(16,t+1),last,t,512)
                np.testing.assert_array_equal(p[0],p[1])
                ctx=np.zeros(2,int)
                bits=radio.encode(ctx,p[:,a])
                grants=radio.grant(ctx,p[:,b],bits)
                assert bits[0]==bits[1] and grants[0]==grants[1]
            env.step(motion,grants)
            for j,sender in enumerate(env.audit()["last_sender"]):
                if sender>=0:
                    last[j,sender]=t+1
    return dict(ticks=24,changed_unobserved_hazards=36,changed_unobserved_pois=25)


def promotion_from_receipts(roster,decision):
    with (adaptive.FIELD/"effects.csv").open(newline="") as f:
        reference={(r["suite"],r["metric"]):r for r in csv.DictReader(f)
                   if r["team"]=="release" and r["opponent"]=="previous"}
    result=[]
    passed={}
    for suite,threshold in (("nominal",-.0025),("dense",0.)):
        grids=load_pool(adaptive.FIELD/"pools"/f"{suite}.npz")
        denominator=np.array([[(g!=1).sum()-4,(g==2).sum()] for g in grids])
        matrix=[]
        for label in ("release","previous"):
            observations=[]
            for p in sorted((adaptive.FIELD/"episodes"/suite/label).glob("*.csv")):
                with p.open(newline="") as f:
                    records=list(csv.DictReader(f))
                assert [r["map_hash"] for r in records]==[digest(g) for g in grids]
                assert all(r["team"]==roster[label] and int(r["draw"])==int(p.stem) for r in records)
                count=np.array([[int(r["unique_cells"]),int(r["unique_pois"])] for r in records])
                observations.append(count/denominator)
            matrix.append(np.mean(observations,axis=0))
        diff=matrix[0]-matrix[1]
        n=len(grids)
        rng=np.random.default_rng(362017)
        # Batch the multinomials. Every bootstrap observation resamples whole paired maps.
        means=np.vstack([rng.multinomial(n,np.full(n,1/n),size=500)@diff/n for _ in range(40)])
        lo,hi=np.percentile(means,[1.25,98.75],axis=0)
        passed[suite]=bool(np.all(lo>threshold))
        for j,name in enumerate(("coverage","poi_coverage")):
            r=reference[suite,name]
            np.testing.assert_allclose([diff[:,j].mean(),lo[j],hi[j]],
               [float(r[k]) for k in ("difference","low975","high975")],rtol=0,atol=1.e-10)
            result.append(dict(suite=suite,metric=name,delta=float(diff[:,j].mean()),low975=float(lo[j]),
                               high975=float(hi[j]),threshold=threshold,passed=bool(lo[j]>threshold)))
    assert passed==decision["criteria"] and all(passed.values())==decision["promoted"]
    return result


def main():
    from lunar.field_trial import objects,sealed
    decision=json.loads((adaptive.FIELD/"decision.json").read_text())
    roster=sealed()
    if decision["promoted"]:
        adaptive.deployed()
    proof=[]
    for suite,i in (("nominal",37),("dense",17)):
        grid=load_pool(adaptive.FIELD/"pools"/f"{suite}.npz")[i]
        for label in adaptive.LABELS:
            path=adaptive.FIELD/"episodes"/suite/label/f"{adaptive.DRAW}.csv"
            with path.open(newline="") as f:
                row,=[r for r in csv.DictReader(f) if int(r["map"])==i]
            arm=roster[label]
            trace,physical=independent_trace(grid,i,adaptive.DRAW,arm,objects)
            adaptive.ledger(path,trace)
            assert digest(grid)==row["map_hash"] and int(row["target"])==int((grid!=1).sum())-4
            assert int(row["total_pois"])==int((grid==2).sum())
            assert physical["cells"]==int(row["unique_cells"]) and physical["pois"]==int(row["unique_pois"])
            name=f"{suite}_{label}_{i}.json.gz"
            blob=gzip.compress(json.dumps(trace,separators=(",",":")).encode(),mtime=0)
            adaptive.atomic(OUT/name,blob)
            proof.append(dict(suite=suite,map=i,map_hash=digest(grid),label=label,arm=arm,raw=file_sha(path),
                              trace=name,ticks=len(trace["frames"]),verified=physical))
    result=dict(promoted=decision["promoted"],decision_rebuilt=promotion_from_receipts(roster,decision),
                promotion=file_sha(adaptive.FIELD/"decision.json"),roster=file_sha(adaptive.FIELD/"roster.json"),
                matched_hidden_terrain=hidden_layout(roster["release"],objects),replays=proof,
                reconstructed_ticks=sum(r["ticks"] for r in proof))
    adaptive.atomic(OUT/"verified.json",(json.dumps(result,indent=2)+"\n").encode())
    print("Verified four non-demo missions,",result["reconstructed_ticks"],"physical ticks and paired hidden terrain.")


if __name__=="__main__":
    main()
