"""Generate follow-up research figures directly from archived mission outcomes."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("results/extension")
OUT = ROOT/"figures"
COLORS = {"guided":"#06665b","full":"#254b88","frontier":"#af5920","uniform":"#916a82","prior":"#657675"}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def export(fig,name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/f"{name}.pdf",bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(OUT/f"{name}.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def endurance():
    fig,ax=plt.subplots(figsize=(7.0,2.78))
    labels = {"full":"Primitive MAPPO","frontier":"Fixed frontier","guided":"Planner-guided MAPPO",
              "uniform":"Uniform proposals","prior":"Untrained planner prior"}
    styles = {"full":":","frontier":"--","guided":"-","uniform":(0,(2,2)),"prior":"-."}
    for method in ("uniform","prior","frontier","guided","full"):
        seen=[]
        for f in sorted((ROOT/"endurance"/"raw"/method).glob("*/episodes_8192.csv")):
            mission=rows(f)
            seen.append(np.array([int(r["hit_100"]) if r["hit_100"] else 8193 for r in mission]))
        expected = 5 if method in ("guided","full") else 1
        if len(seen)!=expected or any(len(s)!=100 for s in seen):
            raise ValueError(f"Incomplete endurance arm {method}")
        event_times=np.unique(np.r_[0,np.concatenate(seen),8192])
        event_times=event_times[event_times<=8192]
        completed=np.mean([np.searchsorted(np.sort(times),event_times,side="right")/len(times)
                           for times in seen],axis=0)
        ax.step(event_times,100*completed,where="post",label=labels[method],
                color=COLORS[method],linestyle=styles[method],lw=2.0 if method=="guided" else 1.6)
    ax.set(xlim=(0,8192),ylim=(-2,102),xlabel="Elapsed joint steps in a mission given 8,192 steps",
           ylabel="Missions complete (%)")
    ax.set_xticks([0,1024,2048,4096,6144,8192],labels=["0","1,024","2,048","4,096","6,144","8,192"])
    ax.set_yticks([0,25,50,75,100])
    ax.axvline(512,color="#a3aab2",ls=":",lw=.8)
    ax.legend(ncols=3,frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.32))
    export(fig,"endurance_completion")


def resources():
    stats={(r["method"],r["metric"]):r for r in rows(ROOT/"teams"/"summary.csv") if r["scale"]=="large"}
    fig,ax=plt.subplots(figsize=(6.8,2.38))
    for name,label,color,mrk in (("clock","480 steps for every team","#254b88","o"),
                                 ("budget","1,440 total rover actions for every team","#af5920","s")):
        points=[stats["full_"+name+"_n"+str(n),"coverage_auc"] for n in (2,3,4,5)]
        y=100*np.array([float(x["mean"]) for x in points])
        lo=100*np.array([float(x["cross_low"]) for x in points])
        hi=100*np.array([float(x["cross_high"]) for x in points])
        ax.plot([2,3,4,5],y,color=color,marker=mrk,lw=2,label=label)
        ax.fill_between([2,3,4,5],lo,hi,color=color,alpha=.12)
    ax.set(xlabel="Number of rovers",ylabel="Mean delivered coverage (%)",xticks=[2,3,4,5])
    ax.legend(frameon=False,loc="upper left",fontsize=8)
    export(fig,"team_action_budget")


def main():
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#87919c",
                         "axes.grid":True,"axes.grid.axis":"y","grid.alpha":.18,"axes.axisbelow":True,
                         "axes.labelcolor":"#253344","text.color":"#253344","xtick.color":"#455260",
                         "ytick.color":"#455260","pdf.fonttype":42})
    endurance()
    resources()


if __name__=="__main__":
    main()
