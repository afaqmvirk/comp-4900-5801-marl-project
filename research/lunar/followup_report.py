"""Build follow-up tables, empirical figures, and the typeset experiment supplement."""

import argparse
import math
from pathlib import Path
import subprocess

from .followup_figures import ROOT, main as figures, rows


REPORT = Path("report/followup")
DISPATCH = {"full":"Primitive MAPPO", "frontier":"Fixed frontier", "guided":"Planner-guided MAPPO",
            "random16_frontier":"Random 16, then frontier","frontier112_full":"Frontier 112, then primitive",
            "full16_frontier":"Primitive 16, then frontier","full16_guided":"Primitive 16, then guided"}
ENDURANCE = {"full":"Primitive MAPPO","frontier":"Fixed frontier, Q32","frontier128":"Fixed frontier, Q128",
             "uniform":"Uniform proposals","prior":"Untrained planner prior","guided":"Planner-guided MAPPO"}
GUIDED = {"full":"Primitive MAPPO (full reward)","learned":"Planner-guided MAPPO (shared reward)",
          "frontier":"Nominal frontier","frontier_high":"High-threshold frontier (Q128)",
          "frontier_low":"Low-threshold frontier (Q4)","uniform":"Uniform proposals","prior":"Untrained planner prior"}


def indexed(f,names):
    return {tuple(row[k] for k in names):row for row in rows(ROOT/f)}


def pct(row,col="mean"):
    return f"{100*float(row[col]):.1f}"


def effect(row,low,high):
    return f"{100*float(row['mean']):+.2f} [{100*float(row[low]):+.2f}, {100*float(row[high]):+.2f}]"


def table(name,records):
    (REPORT/f"{name}.tex").write_text("\n".join(" & ".join(items)+r" \\" for items in records)+"\n")


def build():
    d=indexed("dispatch/summary.csv",("method","metric"))
    table("dispatch",[[label,*[pct(d[key,k]) for k in ("coverage_t16","coverage_auc","coverage","complete")]]
                      for key,label in DISPATCH.items()])
    data=[]
    for method,label in ENDURANCE.items():
        episodes = [r for p in (ROOT/"endurance"/"raw"/method).glob("*/episodes_8192.csv") for r in rows(p)]
        exp=500 if method in ("full","guided") else 100
        if len(episodes)!=exp:
            raise ValueError(f"Incomplete endurance results: {method}")
        times=sorted(int(r["hit_100"]) if r["hit_100"] else math.inf for r in episodes)
        median=times[(len(times)-1)//2]
        completed=sum(t<=8192 for t in times)
        data.append([label,f"{completed}/{len(times)}", f"{median:,}" if math.isfinite(median) else "Unreached",
                     f"{100*sum(float(r['coverage']) for r in episodes)/len(episodes):.1f}",
                     f"{100*sum(float(r['coverage_auc']) for r in episodes)/len(episodes):.1f}"])
    table("endurance",data)
    h=indexed("hybrid/summary.csv",("scale","method","metric"))
    table("guided",[[label,pct(h["base",key,"coverage_auc"]),pct(h["base",key,"complete"]),
                    pct(h["large",key,"coverage_auc"]),pct(h["large",key,"coverage"])]
                    for key,label in GUIDED.items()])
    t=indexed("transport/seed_map_auc_intervals.csv",("scale","method","contrast"))
    table("radio",[[scale,method.title(),effect(t[k,method,"transport_given_read"],"ci_low","ci_high"),
                   effect(t[k,method,"reading_given_full"],"ci_low","ci_high")]
                  for k,scale in (("base",r"$16\times16$"),("large",r"$64\times64$")) for method in ("full","shared")])
    c=indexed("credit/sensitivity.csv",("contrast",))
    rep=indexed("replication/contrasts.csv",("contrast","metric"))["full_minus_shared","coverage_auc"]
    line = [[label,effect(c[key,],"two_way_low","two_way_high"),c[key,]["seed_wins"]+"/5"]
           for key,label in (("difference_main","Deletion credit main effect"),("shaping_main","Discovery shaping main effect"),
                             ("interaction","Credit--shaping interaction"),("full_minus_shared","Full minus shared, original seeds"),
                             ("deletion_shaped_minus_full","Pure minus 75\\% deletion, with shaping"))]
    line.append(["Full minus shared, new seeds",effect(rep,"cross_low","cross_high"),rep["positive_seed_means"]+"/10"])
    table("credit",line)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables-only",action="store_true")
    args=p.parse_args()
    build()
    if not args.tables_only:
        figures()
        for _ in range(2):
            subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","rover-followup.tex"],
                           cwd=REPORT,check=True,stdout=subprocess.DEVNULL)


if __name__=="__main__":
    main()
