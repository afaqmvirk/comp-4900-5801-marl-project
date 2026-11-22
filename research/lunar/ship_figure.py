"""Render the first registered replay and paired confirmation effects."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .maps import digest

ROOT = Path("results/ship")
DEMO = ROOT/"demo"
PAPER = "#ffffff"
INK = "#182830"
MUTED = "#53656a"
TEAL = "#036f68"
ORANGE = "#ab5628"
PALETTE = ("#eee9dd", "#96c9b4", "#607078", "#16705b", "#273345")
NAMES = ("Historical team", "Release team")
MAP_LEGEND = ("Undelivered target", "Delivered target", "Hazard", "Delivered POI", "Launch area")


def read_replay(path):
    content = Path(path).read_text(encoding="utf8")
    start = content.index('{"side":')
    replay, _ = json.JSONDecoder().raw_decode(content[start:])
    grid = np.asarray(replay["grid"],np.uint8).reshape(replay["side"],-1)
    if digest(grid)!=replay["map_hash"] or len(replay["panels"])!=2:
        raise ValueError("Replay grid or roster differs")
    lander, = np.argwhere(grid==3)
    for panel in replay["panels"]:
        targets=(grid!=1)
        targets[tuple(lander)]=False
        targets.flat[np.array(panel["positions"][0])]=False
        landed=np.asarray(panel["landed"]).reshape(grid.shape)
        counts=np.asarray(panel["counts"])
        final=len(counts)-1
        if ([int(targets.sum()),int(((grid==2)&targets).sum())]!=[panel["targets"],panel["pois"]]
                or np.any(np.diff(counts,axis=0)<0)):
            raise ValueError("Invalid replay totals")
        expected=[int((targets&(landed<=final)).sum()),int(((grid==2)&targets&(landed<=final)).sum())]
        if expected!=counts[-1].tolist():
            raise ValueError("Reconstructed final receipt counts disagree")
    return grid,replay["panels"]


def tiles(grid,panel,tick):
    landed=np.asarray(panel["landed"]).reshape(grid.shape)<=tick
    data=landed.astype(np.uint8)
    data[grid==1]=2
    data[(grid==2)&landed]=3
    data[grid==3]=4
    data.flat[np.asarray(panel["positions"][0])]=4
    return data


def style_axes(ax):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b8c3c1")
    ax.tick_params(colors=MUTED,labelsize=10,length=0,pad=6)
    ax.yaxis.grid(True,color="#dfe7e4",lw=.8)
    ax.set_axisbelow(True)


def overview(grid,panels,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":MUTED})
    fig=plt.figure(figsize=(10.5,9),facecolor=PAPER)
    fig.text(.075,.953,"What reached the lander",size=24,weight="bold",va="top")
    fig.text(.075,.906,"First nominal confirmation terrain  ·  Three rovers  ·  512 mission steps",
             size=12,color=MUTED,va="top")
    labels=[Patch(facecolor=c,label=n) for c,n in zip(PALETTE,MAP_LEGEND)]
    fig.legend(handles=labels,loc="center",bbox_to_anchor=(.5,.421),frameon=False,
               ncol=5,columnspacing=1.5,handlelength=1.0,handletextpad=.45,fontsize=9.5)
    for k,panel in enumerate(panels):
        x=.075+k*.468
        cells,pois=panel["counts"][-1]
        fig.text(x,.843,NAMES[k],size=16,weight="bold")
        fig.text(x,.811,f"{cells:,} of {panel['targets']:,} cells    ·    {pois} of {panel['pois']} POIs",
                 size=11,color=MUTED)
        ax=fig.add_axes((x,.469,.395,.316))
        ax.imshow(tiles(grid,panel,len(panel["counts"])-1),cmap=ListedColormap(PALETTE),
                  vmin=0,vmax=4,interpolation="nearest")
        y,x0=np.argwhere(grid==3)[0]
        ax.scatter([x0],[y],marker="D",s=32,facecolor=INK,edgecolor="white",lw=1.2)
        ax.set_anchor("W");ax.set_axis_off()
    for j,title in enumerate(("Distinct target cells","Distinct points of interest")):
        x=.075+j*.468
        fig.text(x,.343,title,size=16,weight="bold")
        ax=fig.add_axes((x,.110,.395,.206))
        for k,panel in enumerate(panels):
            y=np.asarray(panel["counts"])[:,j]
            ax.step(np.arange(len(y)),y,where="post",color=(ORANGE,TEAL)[k],
                    lw=2.05,linestyle=("--","-")[k])
        ax.set_xlim(0,512)
        ax.set_ylim(0,panels[0][("targets","pois")[j]]*1.05)
        ax.set_xticks((0,128,256,384,512))
        ax.set_xlabel("Mission step",size=10.5,labelpad=7)
        style_axes(ax)
    fig.legend(handles=[Line2D([],[],color=ORANGE,linestyle="--",lw=2,label=NAMES[0]),
                        Line2D([],[],color=TEAL,lw=2,label=NAMES[1])],loc="center",
               bbox_to_anchor=(.5,.037),frameon=False,ncol=2,fontsize=10,columnspacing=2.5)
    fig.savefig(out,dpi=180,facecolor=PAPER,metadata={"Title":"Lander receipts on the first nominal terrain"})
    plt.close(fig)


def confirmation(out):
    with (ROOT/"confirmation"/"effects.csv").open(newline="") as f:
        indexed={(r["suite"],r["metric"]):r for r in csv.DictReader(f) if r["opponent"]=="historical"}
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":MUTED})
    fig=plt.figure(figsize=(10.5,4.75),facecolor=PAPER)
    fig.text(.075,.913,"Release team versus historical team",fontsize=22,weight="bold")
    fig.text(.075,.84,"Mean paired difference in distinct items delivered at mission end",fontsize=12,color=MUTED)
    suites=("nominal","sparse","dense")
    for j,(metric,label) in enumerate((("unique_cells","Additional target cells"),
                                       ("unique_pois","Additional points of interest"))):
        x=.12+j*.46
        ax=fig.add_axes((x,.24,.335,.41))
        fig.text(x,.71,label,fontsize=14,weight="bold")
        rows=[indexed[(suite,metric)] for suite in suites]
        low=np.array([float(r["low975"]) for r in rows])
        high=np.array([float(r["high975"]) for r in rows])
        val=np.array([float(r["difference"]) for r in rows])
        pos=np.arange(2,-1,-1)
        left=min(0,float(low.min()));right=max(1,float(high.max()))
        span=right-left
        ax.set_xlim(left-.035*span,right+.28*span);ax.set_ylim(-.5,2.5)
        ax.axvline(0,color="#a4b2b1",lw=1)
        for y,l,h,m in zip(pos,low,high,val):
            ax.hlines(y,l,h,color=TEAL,lw=3.2)
            ax.plot([l,h],[y,y],"|",color=TEAL,ms=8,mew=1.2)
            ax.scatter([m],[y],s=42,color=TEAL,edgecolor="white",linewidth=.7,zorder=4)
            ax.text(h+.035*span,y,f"{m:+,.1f}",va="center",fontsize=10.5,weight="bold")
        ax.set_yticks(pos,["Nominal (15%)","Sparse (8%)","Dense (25%)"])
        style_axes(ax);ax.yaxis.grid(False);ax.xaxis.grid(True,color="#e2e9e5")
        ax.locator_params(axis="x",nbins=4)
    n=[int(indexed[(s,"unique_cells")]["maps"]) for s in suites]
    sizes="  ·  ".join(f"{s.title()} {k:,}" for s,k in zip(suites,n))
    fig.text(.075,.112,"Bars show 97.5% paired bootstrap intervals across terrains. Percentages indicate hazard density.",
             color=MUTED,fontsize=10.5)
    fig.text(.075,.057,f"Independent terrains by suite     {sizes}",color=MUTED,fontsize=10)
    fig.savefig(out,dpi=180,facecolor=PAPER,metadata={"Title":"Paired changes in delivered cells and POIs"})
    plt.close(fig)


def animation(grid,panels,out):
    from matplotlib.font_manager import FontProperties,findfont
    font=lambda size,bold=False:ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans",
                                 weight="bold" if bold else "normal")),size)
    title,body,small=font(20,True),font(15),font(13)
    colors=np.array([[int(c[j:j+2],16) for j in (1,3,5)] for c in PALETTE],np.uint8)
    cell=5;side=len(grid);width=side*cell;pad=20;gap=30
    images=[]
    final=max(len(p["counts"])-1 for p in panels)
    times=list(range(0,final+1,8))
    if times[-1]!=final:times.append(final)
    for step in times:
        image=Image.new("RGB",(2*width+2*pad+gap,width+125),PAPER)
        paint=ImageDraw.Draw(image)
        paint.text((pad,10),f"Shared-radio mission   ·   Step {step} of {final}",fill=INK,font=title)
        for k,p in enumerate(panels):
            t=min(step,len(p["counts"])-1);ox=pad+k*(width+gap);oy=70
            paint.text((ox,43),NAMES[k],fill=INK,font=body)
            terrain=Image.fromarray(colors[tiles(grid,p,t)]).resize((width,width),Image.Resampling.NEAREST)
            image.paste(terrain,(ox,oy))
            for pos in p["positions"][t]:
                x=ox+(pos%side)*cell+cell//2;y=oy+(pos//side)*cell+cell//2
                paint.ellipse((x-3,y-3,x+3,y+3),fill="#612b82",outline="white",width=1)
            cells,poi=p["counts"][t]
            paint.text((ox,oy+width+5),f"{cells:,} cells   ·   {poi} POIs delivered",fill=INK,font=body)
        paint.text((pad,width+101),"Green cells have reached the lander. Purple dots mark rover positions.",
                   fill=MUTED,font=small)
        images.append(image)
    durations=[105]*len(images);durations[0]=800;durations[-1]=1700
    images[0].save(out,save_all=True,append_images=images[1:],duration=durations,loop=0,optimize=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path,default=DEMO/"mission.html")
    p.add_argument("--out",type=Path,default=DEMO)
    p.add_argument("--aggregate",action="store_true")
    p.add_argument("--gif",action="store_true")
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    grid,panels=read_replay(args.replay)
    overview(grid,panels,args.out/"overview.png")
    if args.aggregate:confirmation(args.out/"confirmation.png")
    if args.gif:animation(grid,panels,args.out/"mission.gif")
