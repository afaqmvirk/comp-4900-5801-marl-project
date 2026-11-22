"""Make the study figures from completed validation logs and paired held-out summaries."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np

from .analyze import interval
from .study import SCALES, SEEDS


METHODS = {
    "full": ("Difference + shaping", "#AD4724", "-"),
    "shared": ("Shared reward", "#235C91", "--"),
    "flat": ("Flat reward", "#16765F", ":"),
}
EFFECTS = {
    "full_minus_shared": ("Full minus shared", {"full": 1, "shared": -1}),
    "difference_main": ("Difference credit", {"full": .5, "difference": .5, "shaping": -.5, "shared": -.5}),
    "shaping_main": ("Discovery shaping", {"full": .5, "shaping": .5, "difference": -.5, "shared": -.5}),
    "interaction": ("Interaction", {"full": 1, "shared": 1, "difference": -1, "shaping": -1}),
}
INK = "#232F39"
NEUTRAL = "#65747D"


def records(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def chart_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8B959A",
        "axes.linewidth": .6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": .5, "ytick.major.width": .5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def export(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(folder / f"{name}.png", dpi=300)
    plt.close(fig)


def learning_data(root):
    curves = {}
    for scale in ("base", "large"):
        expected = SCALES[scale][4]
        common_steps = None
        for method in METHODS:
            values = []
            for seed in SEEDS:
                run = root / "runs" / scale / method / str(seed)
                complete = json.loads((run / "complete.json").read_text())
                if complete != {"joint_steps": expected, "seed": seed}:
                    raise ValueError(f"Unexpected training budget or seed in {run}")
                rows = records(run / "validation.csv")
                steps = np.array([int(row["steps"]) for row in rows])
                auc = np.array([float(row["coverage_auc"]) for row in rows])
                if steps[0] != 0 or steps[-1] != expected or (np.diff(steps) <= 0).any():
                    raise ValueError(f"Incomplete learning curve in {run}")
                if (not np.isfinite(auc).all() or (auc < 0).any() or (auc > 1).any()
                        or (common_steps is not None and not np.array_equal(steps, common_steps))):
                    raise ValueError(f"Invalid values or unmatched validation schedule in {run}")
                common_steps = steps
                values.append(auc)
            curves[scale, method] = common_steps, np.stack(values)
    return curves


def plot_learning(curves, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.26), sharey=True)
    fig.subplots_adjust(left=.095, right=.985, top=.82, bottom=.26, wspace=.16)
    for ax, scale, dimension in zip(axes, ("base", "large"), (16, 64)):
        for method, (label, color, linestyle) in METHODS.items():
            steps, auc = curves[scale, method]
            x = steps / 1e6
            ax.fill_between(x, auc.min(0), auc.max(0), color=color, alpha=.13, linewidth=0)
            ax.plot(x, auc.mean(0), label=label, color=color, linestyle=linestyle,
                    linewidth=1.8, marker="o", markersize=2.6, markeredgewidth=0)
        ax.set_title(f"{dimension} × {dimension} grid  ·  {SCALES[scale][3]}-step horizon", pad=7)
        ax.grid(axis="y", color="#D9DEE1", linewidth=.6)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlim(-.015 * x[-1], 1.015 * x[-1])
    axes[0].set_ylim(-.015, 1.015)
    axes[0].set_yticks(np.linspace(0, 1, 6))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Delivered-coverage area")
    fig.text(.55, .115, "Joint training steps (millions)", ha="center")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.54, 1.01), fontsize=8.6, handlelength=2.5, columnspacing=1.7)
    fig.text(.5, .025, "Lines show the mean across five seeds. Shading spans the seed range on 48 validation maps.",
             ha="center", fontsize=8, color=NEUTRAL)
    export(fig, output, "validation_learning")


def effects_data(root):
    seeds = {(row["method"], int(row["seed"])): float(row["coverage_auc"])
             for row in records(root / "seed_means.csv")
             if row["scale"] == "base" and row["condition"] == "nominal"}
    reference = {row["comparison"]: row for row in records(root / "contrasts.csv")
                 if row["scale"] == "base" and row["condition"] == "nominal"
                 and row["metric"] == "coverage_auc"}
    points = {}
    for name, (label, weights) in EFFECTS.items():
        matches = np.array([sum(w * seeds[method, s] for method, w in weights.items()) for s in SEEDS])
        summary = np.asarray(interval(matches))
        reported = np.array([float(reference[name][k]) for k in ("mean", "low", "high")])
        np.testing.assert_allclose(summary, reported, atol=1e-10)
        points[label] = matches * 100, summary * 100
    return points


def plot_effects(effects, output):
    fig, ax = plt.subplots(figsize=(6.65, 3.18))
    fig.subplots_adjust(left=.25, right=.97, top=.83, bottom=.25)
    ax.axvline(0, color="#50606B", linestyle=(0, (2, 2)), linewidth=1)
    ax.grid(axis="x", color="#D9DEE1", linewidth=.55)
    seed_color, mean_color = "#637C88", "#A34625"
    for i, (matches, (mean, low, high)) in enumerate(effects.values()):
        y = len(effects) - i - 1
        # Stable vertical offsets expose tied seed values without moving the estimated effects.
        ax.scatter(matches, y + np.linspace(-.21, .21, len(matches)), s=19, marker="o",
                   linewidths=.7, facecolors="white", edgecolors=seed_color, zorder=3)
        ax.errorbar(mean, y, xerr=np.array([[mean - low], [high - mean]]), fmt="D",
                    color=mean_color, markeredgecolor="white", markeredgewidth=.6,
                    markersize=6.8, elinewidth=2.1, capsize=3.3, zorder=4)
    ax.set_ylim(-.48, len(effects) - .47)
    ax.set_yticks(np.arange(len(effects))[::-1], list(effects))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Change in delivered-coverage area (percentage points)", labelpad=6)
    ax.xaxis.set_major_locator(MaxNLocator(7, symmetric=True))
    ax.margins(x=.1)
    handles = [Line2D([], [], marker="o", color=seed_color, linestyle="", markersize=5,
                      markerfacecolor="white", label="Paired seed"),
               Line2D([], [], marker="D", color=mean_color, markersize=5, linewidth=2,
                      label="Mean and 95% bootstrap interval")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.56, 1),
               ncol=2, fontsize=8.5, columnspacing=1.8)
    fig.text(.55, .038, "Five training seeds, each evaluated on the same 100 held-out maps.",
             ha="center", fontsize=8.1, color=NEUTRAL)
    export(fig, output, "reward_factorial")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", choices=["learning", "factorial"])
    args = parser.parse_args()
    folder = args.output or args.results / "figures"
    chart_style()
    if args.only in (None, "learning"):
        plot_learning(learning_data(args.results), folder)
    if args.only in (None, "factorial"):
        plot_effects(effects_data(args.results), folder)


if __name__ == "__main__":
    main()
