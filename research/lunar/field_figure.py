"""Render the locked first-map replay and field-trial comparison."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .field_trial import OUT,read,rows
from .ship_figure import animation, overview, read_replay


def main():
    if not read(OUT/"decision.json")["promoted"]:
        raise RuntimeError("Only a promoted team has a field replay")
    folder=OUT/"demo"
    grid,panels=read_replay(folder/"mission.html")
    overview(grid,panels,folder/"overview.png")
    animation(grid,panels,folder/"mission.gif")
    records={(r["suite"],r["team"]):r for r in rows(OUT/"means.csv")}
    order=("sparse","nominal","dense")
    labels=("Sparse · 8%","Standard · 15%","Dense · 25%")
    palette=("#428071","#b98845","#52657d")
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),sharey=True)
    for ax,metric,title in zip(axes,("coverage","poi_coverage"),("Unique terrain delivered","High-value discoveries delivered")):
        for i,(choice,legend) in enumerate(zip(("historical","hand","release"),("Historical frontier team","Best hand team for density","Released team"))):
            scores=[100*float(records[s,f"best_hand_{s}" if choice=="hand" else choice][metric]) for s in order]
            ax.plot(range(3),scores,"o-",linewidth=2.1,markersize=5.5,color=palette[i],label=legend)
            if choice=="release":
                for x,y in enumerate(scores):
                    ax.annotate(f"{y:.1f}%",(x,y),xytext=(0,7),textcoords="offset points",ha="center",
                                color=palette[i],fontsize=9,weight="bold")
        ax.set_title(title,fontsize=12,loc="left",pad=12,weight="bold")
        ax.set_xticks(range(3),labels,fontsize=9)
        ax.set_xlim(-.24,2.24);ax.set_ylim(50,104);ax.set_yticks([50,60,70,80,90,100])
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="both",length=0)
    axes[0].set_ylabel("Delivered by the deadline (%)",fontsize=10)
    fig.suptitle("Lander receipts across 1,152 unseen terrains",x=.08,ha="left",fontsize=20,weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=3,fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.19,wspace=.15)
    fig.savefig(folder/"field-performance.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":main()
