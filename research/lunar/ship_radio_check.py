"""Reconstruct every local packet-history feature from raw sensor and ordinary radio events."""
from collections import deque
import csv
from functools import lru_cache
import json

import numpy as np

from .decision_experiment import json_write
from .maps import digest, load_pool
from .replay_check import clear_segment, DIRECTIONS
from .slot_env import SlotEnv, verify_slot_trace
from . import ship_radio, ship_radio_sweep
from .ship_mission import load_motor


def mission(g,mid,motor,radio,expected):
    z=len(g)
    board={(x,y):int(g[y,x]) for y in range(z) for x in range(z)}
    domain=set(board)
    hazards={p for p in board if board[p]==1}
    pois={p for p in board if board[p]==2}
    lander,=[p for p in board if board[p]==3]
    starts={(lander[0],lander[1]-1),(lander[0],lander[1]+1),(lander[0]+1,lander[1])}
    initial={lander,*starts}
    targets=domain-initial-hazards
    mymap=[set(initial) for _ in range(3)]
    ack=[set(initial) for _ in range(3)]
    certified=[set() for _ in range(3)]
    sent_peer=[set() for _ in range(3)]
    heard=[[set() for _ in range(3)] for _ in range(3)]
    contact=deque(maxlen=16)
    last=np.zeros(3,int)
    delivered=set()
    rng=np.random.default_rng(np.random.SeedSequence([331711,mid]))
    checked = inferred = uncertain = 0
    @lru_cache(maxsize=None)
    def los(a,b):
        return clear_segment(a,b,hazards)
    trace=dict(terrain=g.tolist(),horizon=512,period=8,frames=[])
    with SlotEnv(1) as env:
        env.reset(g[None])
        for t in range(512):
            state=env.state()
            pos=[(int(v)%z,int(v)//z) for v in state["pos"][0]]
            heading=state["heading"][0].tolist()
            direct=[los(p,lander) for p in pos]
            adjacent=[[i!=j and los(p,q) for j,q in enumerate(pos)] for i,p in enumerate(pos)]
            for i,((x,y),h) in enumerate(zip(pos,heading)):
                dx,dy=DIRECTIONS[h]
                for f in range(5):
                    for lateral in range(-f,f+1):
                        new=(x+f*dx-lateral*dy,y+f*dy+lateral*dx)
                        if new in board and los((x,y),new):
                            mymap[i].add(new)
            obs,mask=env.local()
            radio.observe(env,obs,t)
            motor_command=motor.motor(env,obs,mask,rng.random((1,3)))
            contact.append(direct)
            grant=0
            if (t+1)%8==0:
                signal=env.slot()
                req,holder=signal["requester"][0],signal["holder"][0]
                extra,pending,pending_poi=[],[],[]
                for i in range(3):
                    local=(mymap[i]&targets)-ack[i]
                    pending.append(len(local))
                    pending_poi.append(len(local & pois))
                    assert certified[i] <= delivered
                    credible=local-certified[i]
                    might_need=set().union(*(credible-heard[i][j] for j in range(3) if adjacent[i][j]))
                    fresh=might_need-sent_peer[i]
                    solo=credible-set.union(*heard[i])
                    extra.append([n for s in (credible,might_need,fresh,solo) for n in (len(s),len(s&pois))])
                np.testing.assert_array_equal(extra,radio.extra[0])
                np.testing.assert_array_equal(pending,signal["pending"][0])
                np.testing.assert_array_equal(pending_poi,signal["pending_poi"][0])
                checked+=3*8
                private=np.array([pending,pending_poi,direct,np.any(adjacent,axis=1),
                                  np.mean(contact,axis=0),t-last,np.full(3,t/512),obs[0,:,84]]).T
                c=np.array([int(t>=256)])
                bit=radio.encode(c,private[[req]])
                grant=int(radio.grant(c,private[[holder]],bit)[0])
            r,done=env.step(motor_command,grant)
            a,m=env.audit(),env.metrics()
            actions=a["last_actions"][0].tolist()
            for i,act in enumerate(actions):
                if act!=3:
                    continue
                last[i]=t+1
                packet=mymap[i].copy()
                if direct[i]:
                    delivered.update(packet&targets)
                    ack[i].update(packet)
                if any(adjacent[i]):
                    sent_peer[i].update(packet)
                for j in range(3):
                    if adjacent[j][i]:
                        heard[j][i].update(packet)
                        mymap[j].update(packet)
                        unknown=domain-mymap[j]
                        if clear_segment(pos[i],lander,hazards|unknown):
                            certified[j].update(packet&targets)
                            inferred+=1
                        elif direct[i]:
                            uncertain+=1
            np.testing.assert_equal(len(delivered),a["delivered"][0])
            trace["frames"].append(dict(t=t+1,pos=state["pos"][0].tolist(),heading=heading,
                motors=motor_command[0].tolist(),grant=grant,actions=actions,coverage=m["coverage"][0],
                relay_cells=int(m["relay_cells"][0]),sends=int(m["sends"][0]),team_reward=float(r[0,0,0])))
            if done[0]:
                break
    trace.update(end_pos=a["pos"][0].tolist(),end_heading=a["heading"][0].tolist(),
                 final_metrics={k:float(v[0]) for k,v in m.items()})
    result=verify_slot_trace(trace)
    for k in ("coverage","poi_coverage","coverage_auc","relay_cells","sends"):
        np.testing.assert_allclose(result[k],float(expected[k]),atol=1e-10,rtol=0)
    np.testing.assert_equal(len(delivered),int(float(expected["unique_cells"])))
    np.testing.assert_equal(len(delivered&pois),int(float(expected["unique_pois"])))
    return dict(map=mid,map_hash=digest(g),cells=len(delivered),pois=len(delivered&pois),
                checked_local_features=checked,certifiable_heard_packets=inferred,
                actual_uplinks_uncertifiable_locally=uncertain,**result)


def main():
    results=[]
    maps=load_pool(ship_radio.VALID)
    for module,motion in ((ship_radio,"frontier"),(ship_radio_sweep,"planner-sweep")):
        choices=json.loads((module.OUT/"selection.json").read_text())["choices"]
        with (module.OUT/"validation_episodes.csv").open(newline="") as stream:
            raw=list(csv.DictReader(stream))
        for controller in ("learned","hand"):
            for mid in (0,1):
                expected,=[r for r in raw if r["name"]==choices[controller] and int(r["map"])==mid]
                record=mission(maps[mid],mid,load_motor(motion),module.load_radio(controller),expected)
                results.append(dict(motor=motion,radio=controller,**record))
    json_write(ship_radio.OUT/"private_replay.json",dict(missions=results,
               verified_ticks=sum(r["steps"] for r in results),
               verified_features=sum(r["checked_local_features"] for r in results)))
    print("Verified",len(results),"private packet histories and full physical replays",flush=True)


if __name__=="__main__":
    main()
