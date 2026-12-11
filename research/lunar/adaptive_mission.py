"""Play a comparison between the promoted field policy and the historical rover team."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

from . import mission
from .maps import digest, load_pool
from .ship_mission import ROOT, read


FIELD=ROOT/"field"
DEMO=FIELD/"demo"
DRAW=817001
LABELS=("historical","release")
HAZARDS={8:"Sparse",15:"Nominal",25:"Dense"}


def comparison(grid,map_id,draw,teams):
    """Run two real teams on identical terrain and replay their physical science ledgers.

    Each tuple contains its arm name, motor controller and radio controller. The
    controller objects belong to one mission and may hold private history.
    """
    if len(teams)!=2:
        raise ValueError("A comparison requires the historical team and the field team")
    traces=[]
    for arm,motor,radio in teams:
        traces.append(mission.capture(grid,arm,draw,map_id,motor_policy=motor,radio_policy=radio))
    return dict(side=len(grid),grid=grid.ravel().tolist(),map_hash=digest(grid),
                panels=[mission.playback(t) for t in traces]),traces


def render(payload):
    hazard=payload.get("hazards",15)
    options="".join(f'<option value="{k}"{" selected" if k==hazard else ""}>{label} ({k}%)</option>'
                    for k,label in HAZARDS.items())
    control=('<label for="hazards">Hazard level</label><select name="hazards" id="hazards" '
             'onchange="this.form.requestSubmit()">'+options+'</select>')
    return (mission.render(payload)
            .replace("Previous best team","Historical team")
            .replace("Release team","Adaptive team")
            .replace("<button>Run mission</button>",control+"<button>Run mission</button>")
            .replace("Three rovers, one radio slot",f"{HAZARDS[hazard]} terrain ({hazard}% hazard setting). Three rovers, one radio slot")
            .replace("Lunar survey · Mission replay","Lunar survey · Adaptive mission replay"))


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    tmp=Path(f.name)
    try:
        with f:
            f.write(data)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def ledger(path,trace):
    with path.open(newline="") as f:
        row,=[r for r in csv.DictReader(f) if int(r["map"])==trace["map"]]
    if row["map_hash"]!=trace["map_hash"] or int(row["draw"])!=trace["draw"]:
        raise ValueError(f"Terrain or draw mismatch in {path}")
    if row["team"]!=trace["team"]:
        raise ValueError(f"Deployed arm identity differs from {path}")
    final=trace["frames"][-1]
    if [final["cells"],final["points"]]!=[int(row["unique_cells"]),int(row["unique_pois"])]:
        raise ValueError(f"Independent replay counts differ from {path}")
    for key,value in trace["final_metrics"].items():
        if not math.isclose(float(row[key]),value,rel_tol=0,abs_tol=1.e-9):
            raise ValueError(f"Mission mismatch for {key} in {path}")


def archive_or_verify(payload,traces,labels,raw_paths,*,verify):
    artifacts={}
    for label,trace,path in zip(labels,traces,raw_paths,strict=True):
        ledger(path,trace)
        archived=DEMO/(label+".json.gz")
        if verify:
            if json.loads(gzip.decompress(archived.read_bytes()))!=trace:
                raise ValueError(f"Archived {label} replay differs from its new one-lane execution")
        else:
            artifacts[archived]=gzip.compress(json.dumps(trace,separators=(",",":")).encode(),mtime=0)
    page=render(payload).encode()
    if verify:
        if (DEMO/"mission.html").read_bytes().replace(b"\r\n",b"\n")!=page:
            raise ValueError("Archived adaptive demo differs from its verified mission histories")
    else:
        artifacts[DEMO/"mission.html"]=page
        for path,data in artifacts.items():
            atomic(path,data)


def print_outcomes(payload):
    for name,panel in zip(("Historical","Adaptive"),payload["panels"]):
        cells,pois=panel["counts"][-1]
        print(f"{name} team delivered {cells}/{panel['targets']} cells and {pois}/{panel['pois']} POIs.")


def deployed():
    from .decision_experiment import file_sha
    decision_file=FIELD/"decision.json"
    decision=read(decision_file) if decision_file.is_file() else {}
    if decision.get("promoted") is not True:
        raise RuntimeError("The field-study decision has not promoted an adaptive team")
    roster=read(FIELD/"roster.json")
    seal=FIELD/"seal.json"
    if decision["roster_hash"]!=file_sha(seal) or read(seal)["roster"]!=roster:
        raise ValueError("Field roster differs from the sealed promotion decision")
    historical=read(ROOT/"confirmation/roster.json")["historical"]
    if historical!={"kind":"fixed","arms":[roster["historical"]]}:
        raise ValueError("Field demonstration must use the published historical comparator")
    return {k:roster[k] for k in LABELS}


def simulate(grid,map_id,draw,roster):
    from .field_trial import objects
    teams=[(roster[key],*objects(roster[key])) for key in LABELS]
    return comparison(grid,map_id,draw,teams)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--seed",type=int,help="Generate a new terrain at the chosen hazard level")
    mode.add_argument("--serve",action="store_true",help="Run fresh simulations in a local browser")
    mode.add_argument("--archive-demo",action="store_true",help="Rebuild the field demonstration on nominal map zero")
    mode.add_argument("--verify-demo",action="store_true",help="Reconstruct both archived missions and compare their raw episode receipts")
    p.add_argument("--port",type=int,default=8787)
    p.add_argument("--hazards",type=int,choices=tuple(HAZARDS),help="Hazard percentage for a generated seed or the initial live terrain (default 15)")
    p.add_argument("--html",type=Path,default=Path("adaptive_mission.html"))
    args=p.parse_args()
    if args.hazards is not None and args.seed is None and not args.serve:
        p.error("--hazards applies to --seed or --serve; the archived terrain has a fixed nominal hazard setting")
    hazard=args.hazards or 15
    roster=deployed()
    if args.serve:
        def terrain(seed,query):
            selected=query.get("hazards",[str(hazard)])[0]
            if selected not in tuple(map(str,HAZARDS)):
                raise ValueError("Choose a hazard percentage of 8, 15 or 25")
            level=int(selected)
            return mission.generated_grid(seed,level/100),{"hazards":level}
        mission.serve(args.port,simulation=lambda grid,i,d:simulate(grid,i,d,roster)[0],
                      render_page=render,draw_seed=DRAW,terrain_request=terrain)
        return
    if args.seed is None:
        grid=load_pool(FIELD/"pools/nominal.npz")[0]
    else:
        try:
            grid=mission.generated_grid(args.seed,hazard/100)
        except ValueError as exc:
            p.error(str(exc))
    payload,traces=simulate(grid,0,DRAW,roster)
    payload["hazards"]=hazard
    if args.verify_demo or args.archive_demo:
        paths=[FIELD/"episodes"/"nominal"/key/f"{DRAW}.csv" for key in LABELS]
        archive_or_verify(payload,traces,LABELS,paths,verify=args.verify_demo)
        out=DEMO/"mission.html"
    else:
        atomic(args.html,render(payload).encode())
        out=args.html
    print_outcomes(payload)
    print(out.resolve())


if __name__=="__main__":
    main()
