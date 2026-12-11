"""Draw the decisions and mission outcomes from the released evidence."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .decision_experiment import ROOT, read_csv


def main():
    metrics = {r["method"]: r for r in read_csv(ROOT / "summary.csv")
               if r["task"] == "primitive" and r["metric"] == "coverage_auc"}
    bins = {r["bin"]: r for r in read_csv(ROOT / "behavior/summary.csv")
            if r["measure"] == "forward_given_motor"}
    specs = [("compressed", "Copied action rates"), ("trained_send", "Restore radio decisions"),
             ("trained_move", "Restore movement decisions"), ("trained", "Full trained policy"),
             ("short_adaptive", "Best validation hand rule")]
    colors = ["#738189", "#986217", "#3D7D9C", "#00786C", "#505964"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#193341",
                         "axes.labelcolor": "#193341", "xtick.color": "#51616A", "ytick.color": "#344650",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.18, 1]})
    for j, (name, label) in enumerate(specs):
        r = metrics[name]
        value, low, high = [100*float(r[k]) for k in ("mean", "cross_low", "cross_high")]
        left.barh(j, value, color=colors[j], height=.47)
        left.errorbar(value, j, xerr=[[value-low], [high-value]], fmt="none", ecolor="#142F39",
                      elinewidth=1.0, capsize=2.5)
        left.text(high+.8, j, f"{value:.1f}%", va="center", fontsize=9)
    left.set_yticks(range(5), labels=[s[1] for s in specs])
    left.set(xlim=(0, 53), xlabel="Mean map coverage received at lander")
    left.set_xticks([0,10,20,30,40,50], labels=["0%","10%","20%","30%","40%","50%"])
    left.invert_yaxis()
    left.set_title("What reached the lander?", loc="left", weight="bold", fontsize=13, pad=16)
    for j, (key, label) in enumerate((("all", "All motor decisions"), ("front_blocked", "Obstruction ahead"))):
        for off, col, what, color in ((-.15, "trained_mean", "Trained", colors[3]),
                                      (.15, "compressed_mean", "Copied rates", colors[0])):
            v = 100*float(bins[key][col])
            right.barh(j+off, v, color=color, height=.24, label=what if j == 0 else None)
            right.text(v + 1.8, j+off, f"{v:.1f}%", fontsize=9, va="center")
    right.set_yticks([0,1], labels=["All motor decisions","Obstruction ahead"])
    right.set(xlim=(0, 108), ylim=(1.55,-.6), xlabel="Chance of choosing forward among motor actions")
    right.set_xticks([0,25,50,75,100], labels=["0%","25%","50%","75%","100%"])
    right.legend(loc="lower left", frameon=False, ncol=2, fontsize=9)
    right.set_title("When did rovers drive forward?", loc="left", weight="bold", fontsize=13, pad=16)
    for ax in (left, right):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DFE4E4", lw=.7)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#B9C3C6")
    fig.subplots_adjust(wspace=.83, bottom=.20, top=.86, left=.19, right=.987)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "learned-movement.png", dpi=180, bbox_inches="tight", pad_inches=.15)
    fig.savefig(out / "learned-movement.pdf", bbox_inches="tight", pad_inches=.15,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    curve = read_csv(ROOT / "relay_offline/budget_curve.csv")
    n = [int(row["contacts"]) for row in curve]
    hits = [int(row["exact"]) for row in curve]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(n, hits, "-o", lw=2.2, color=colors[3], ms=6)
    for x, y in zip(n, hits):
        ax.annotate(f"{y}/10", (x, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10, weight="bold", color=colors[3])
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, labels=[f"{x:,}" for x in n])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set(xlim=(n[0]/1.5, n[-1]*1.5), ylim=(0, 11.8),
           xlabel="Logged relay decisions per training run", ylabel="Teams attaining the optimum")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#DFE4E4", lw=.7)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color("#B9C3C6")
    fig.tight_layout()
    fig.savefig(out / "learned-one-bit.png", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


if __name__ == "__main__":
    main()
