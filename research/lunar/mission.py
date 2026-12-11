"""Run the shipped rover team and openable offline mission comparison."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .evaluate import uniforms_for
from .maps import digest,make_map
from .ship_maps import load
from .ship_mission import ROOT,load_motor,load_radio,read
from .ship_tournament import decisions,sites,split_arm
from .slot_env import SlotEnv,verify_slot_trace
from .slot_mission import slot_inputs
from .slot_receipts import SensedMaps

DEMO=ROOT/"demo"
TEMPLATE=Path(__file__).resolve().parents[1]/"replay"/"mission.html"


def capture(grid,arm,draw,map_id=0,*,motor_policy=None,radio_policy=None):
    motor,radio_name=split_arm(arm)
    policy=load_radio(radio_name) if radio_policy is None else radio_policy
    model=load_motor(motor) if motor_policy is None else motor_policy
    trace=dict(horizon=512,period=8,terrain=grid.tolist(),map=map_id,draw=draw,
               team=arm,map_hash=digest(grid),frames=[])
    contact=np.zeros((16,1,3),np.int16)
    last=np.zeros((1,3),int)
    with SlotEnv(1) as env:
        env.reset(grid[None])
        for t,u in enumerate(uniforms_for(draw,[map_id],512,3)):
            state=env.state()
            x,mask=env.local()
            if hasattr(policy,"observe"):
                policy.observe(env,x,t)
            command=model.motor(env,x,mask,u)
            contact[t%16]=x[...,81]>.5
            grant,bit=0,None
            if (t+1)%8==0:
                slot=env.slot()
                a,b=int(slot["requester"][0]),int(slot["holder"][0])
                private=slot_inputs(slot,x,contact.sum(0)/min(16,t+1),last,t,512)
                ctx=np.array([int(t>=256)])
                sig=policy.encode(ctx,private[:,a])
                bit=int(sig[0])
                grant=int(policy.grant(ctx,private[:,b],sig)[0])
            reward,done=env.step(command,grant)
            audit=env.audit()
            metrics=env.metrics()
            sender=int(audit["last_sender"][0])
            if sender>=0:
                last[0,sender]=t+1
            trace["frames"].append(dict(t=t+1,pos=state["pos"][0].tolist(),heading=state["heading"][0].tolist(),
                   motors=command[0].tolist(),actions=audit["last_actions"][0].tolist(),grant=grant,bit=bit,
                   team_reward=float(reward[0,0,0]),sends=int(metrics["sends"][0]),relay_cells=int(metrics["relay_cells"][0]),
                   coverage=float(metrics["coverage"][0]),cells=int(audit["delivered"][0]),points=int(audit["delivered_poi"][0])))
            if done[0]:
                break
        trace.update(end_pos=audit["pos"][0].tolist(),end_heading=audit["heading"][0].tolist(),
                     final_metrics={k:float(v[0]) for k,v in metrics.items()})
    verified=verify_slot_trace(trace)
    for k,v in trace["final_metrics"].items():
        np.testing.assert_allclose(verified[k],v,rtol=0,atol=1e-9)
    return trace


def playback(trace):
    physical=SensedMaps(trace)
    n=physical.side
    unseen=513
    seen=np.full(n*n,unseen,int)
    landed=np.full(n*n,unseen,int)
    known=set()
    initial=set(physical.lander_map)
    for x,y in initial:
        landed[y*n+x]=0
    frames=trace["frames"]
    positions=[]; counts=[[0,0]]
    end=dict(pos=trace["end_pos"],heading=trace["end_heading"],t=len(frames)+1)
    for t,frame in enumerate([*frames,end]):
        direct,peers=physical.sense(frame)
        positions.append(frame["pos"])
        visible=set.union(*physical.known)
        for x,y in visible-known:
            seen[y*n+x]=t
        known=visible
        if t==len(frames):
            break
        for i,a in enumerate(frame["actions"]):
            if a==3:
                previous=set(physical.lander_map)
                physical.send(i,t+1,direct,peers)
                for x,y in physical.lander_map-previous:
                    landed[y*n+x]=t+1
        cells=len(physical.lander_map & physical.targets)
        points=len(physical.lander_map & physical.pois)
        if (cells,points)!=(frame["cells"],frame["points"]):
            raise ValueError(f"Independent lander ledger differs at tick {t+1}")
        counts.append([cells,points])
    return dict(seen=seen.tolist(),landed=landed.tolist(),positions=positions,counts=counts,
                targets=len(physical.targets),pois=len(physical.pois),team=trace["team"])


def simulate(grid,map_id,draw,archive=False):
    roster=read(ROOT/"confirmation/roster.json")
    panels=[]
    for label in ("historical","release"):
        arm=decisions(roster[label],sites(grid[None]))[0]
        trace=capture(grid,arm,draw,map_id)
        panel=playback(trace)
        panels.append(panel)
        if archive:
            p=DEMO/f"{label}.json.gz"
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(gzip.compress(json.dumps(trace,separators=(",",":")).encode(),mtime=0))
            raw=ROOT/"confirmation/episodes/nominal"/label/f"{draw}.csv"
            with raw.open(newline="") as f:
                record=next(r for r in csv.DictReader(f) if int(r["map"])==map_id)
            if record["team"]!=arm or panel["counts"][-1]!=[int(record["unique_cells"]),int(record["unique_pois"])]:
                raise ValueError("Released policy differs from batched confirmation")
    return dict(side=len(grid),grid=grid.ravel().tolist(),panels=panels,map_hash=digest(grid))


def render(payload):
    return TEMPLATE.read_text(encoding="utf8").replace("__MISSION_DATA__",json.dumps(payload,separators=(",",":")))


def build(grid,map_id,draw,out,archive=False):
    payload=simulate(grid,map_id,draw,archive)
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(render(payload),encoding="utf-8",newline="\n")
    for name,p in zip(("Previous team","Release team"),payload["panels"]):
        c,h=p["counts"][-1]
        print(f"{name}: {c}/{p['targets']} cells, {h}/{p['pois']} points of interest")
    print(out.resolve())
    return payload


def verify_demo():
    from .ship_confirm import DRAWS
    grid=load("nominal")[0]
    roster=read(ROOT/"confirmation/roster.json")
    panels=[]
    for key in ("historical","release"):
        trace=json.loads(gzip.decompress((DEMO/f"{key}.json.gz").read_bytes()))
        if trace["map_hash"]!=digest(grid) or trace["map"]!=0 or trace["draw"]!=DRAWS[0]:
            raise ValueError("Wrong demonstration terrain")
        arm=decisions(roster[key],sites(grid[None]))[0]
        repeated=capture(grid,arm,DRAWS[0])
        if repeated["frames"]!=trace["frames"] or repeated["final_metrics"]!=trace["final_metrics"]:
            raise ValueError("Fresh demonstration rollout differs")
        panels.append(playback(repeated))
    payload=dict(side=len(grid),grid=grid.ravel().tolist(),panels=panels,map_hash=digest(grid))
    expected=render(payload)
    if expected!=(DEMO/"mission.html").read_text(encoding="utf8"):
        raise ValueError("Rendered replay differs from the simulation")
    print("Both full mission replays verified")


def generated_grid(seed,density=.15):
    if not 0<=seed<2**32:
        raise ValueError("Use a seed between 0 and 4294967295")
    rng=np.random.default_rng(seed)
    grid=None
    while grid is None:
        grid,_=make_map(rng,64,density)
    return grid


def serve(port,*,simulation=simulate,render_page=render,draw_seed=None,terrain_request=None):
    from http.server import BaseHTTPRequestHandler,HTTPServer
    from urllib.parse import parse_qs,urlsplit
    from .ship_confirm import DRAWS

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlsplit(self.path)
            if url.path!="/":
                self.send_error(404)
                return
            query=parse_qs(url.query)
            try:
                seed=int(query.get("seed",["42"])[0])
                grid,metadata=(generated_grid(seed),{}) if terrain_request is None else terrain_request(seed,query)
            except ValueError as exc:
                self.send_error(400,str(exc) if terrain_request is not None else "Enter a whole-number terrain seed from 0 to 4294967295")
                return
            payload=simulation(grid,0,DRAWS[0] if draw_seed is None else draw_seed)
            payload["liveSeed"]=seed
            payload.update(metadata)
            body=render_page(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1",port),Handler) as host:
        print(f"Open http://127.0.0.1:{host.server_port}/ for live rover missions. Press Ctrl+C to stop.",flush=True)
        try:
            host.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--seed",type=int,help="Generate a new nominal terrain")
    group.add_argument("--archive-demo",action="store_true",help="Rebuild the demonstration on its locked test terrain")
    group.add_argument("--verify-demo",action="store_true")
    group.add_argument("--serve",action="store_true",help="Run fresh simulations in a local browser")
    ap.add_argument("--port",type=int,default=8787)
    ap.add_argument("--html",type=Path,default=Path("mission.html"))
    args=ap.parse_args()
    if args.serve:
        serve(args.port)
        return
    if args.verify_demo:
        verify_demo()
        return
    from .ship_confirm import DRAWS
    if args.seed is None:
        grid=load("nominal")[0]
    else:
        try:
            grid=generated_grid(args.seed)
        except ValueError as exc:
            ap.error(str(exc))
    build(grid,0,DRAWS[0],DEMO/"mission.html" if args.archive_demo else args.html,args.archive_demo)


if __name__=="__main__":
    main()
