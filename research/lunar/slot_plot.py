"""Plot sealed radio and navigation contrasts from the shared-slot study."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path("results/slot")
METRICS = ("coverage", "poi_coverage")
STYLES = (("#19678A", "o", "Target cells"), ("#AD501E", "D", "Points of interest"))
INK, MUTED, GRID = "#202B31", "#4E5D64", "#DCE1E3"


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def estimates(rows, selector, limits):
    results = []
    for metric in METRICS:
        match = [r for r in rows if r["metric"] == metric and all(r[k] == v for k, v in selector.items())]
        if len(match) != 1 or int(match[0]["maps"]) != 192:
            raise ValueError(f"Expected a single 192-map contrast for {selector} {metric}")
        row = match[0]
        mean, low, high = [100 * float(row[key]) for key in ("mean", *limits)]
        if not np.isfinite([low, mean, high]).all() or not low <= mean <= high:
            raise ValueError("Invalid paired interval")
        results.append((mean, low, high))
    return results


def render_panel(fig, box, headings, names, values, xlim, ticks, foot):
    x0, y0, width, height = box
    ax = fig.add_axes(box)
    fig.text(.032, headings[0], headings[1], fontsize=12.8, fontweight="semibold",
             va="center", color=INK)
    fig.text(.032, headings[0]-.039, headings[2], fontsize=8.9, va="center", color=MUTED)
    ypos = np.arange(len(names))[::-1]
    ax.set(xlim=xlim, ylim=(-.55, len(names)-.43), xticks=ticks, yticks=ypos, yticklabels=names)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.63)
    ax.axvline(0, color="#6E797D", linewidth=1.05)
    ax.tick_params(axis="y", length=0, pad=9, labelsize=9.2)
    ax.tick_params(axis="x", length=0, pad=3, colors=MUTED, labelsize=8.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(foot, fontsize=9.1, labelpad=4, color=INK)
    # Keep numerical point estimates visible even when the two intervals overlap.
    number_x = (.858, .948)
    for xpos, (_, _, label) in zip(number_x, STYLES):
        name = "Cells" if label == "Target cells" else "POIs"
        fig.text(xpos, y0+height+.002, name, ha="center", va="bottom",
                 fontsize=8.8, fontweight="semibold", color=INK)
    for y, pair in zip(ypos, values):
        for j, ((mean, low, high), (color, marker, _)) in enumerate(zip(pair, STYLES)):
            shift = .125 if j == 0 else -.125
            ax.errorbar(mean, y+shift, xerr=[[mean-low], [high-mean]], color=color,
                        capsize=2.8, elinewidth=1.8, capthick=1.35, fmt=marker, markersize=5.8,
                        markeredgecolor="white", markeredgewidth=.65, zorder=3)
            yfig = y0 + height*(y+.55)/(len(names)+.12)
            number = f"{mean:+.2f}".replace("-", "−")
            fig.text(number_x[j], yfig, number, ha="center", va="center", color=color,
                     fontsize=10.1, fontweight="semibold")
    return ax


def make_figure(root=ROOT, output=None):
    radio = load_rows(root/"analysis/radio/contrasts.csv")
    motion = load_rows(root/"analysis/motion/contrasts.csv")
    component = load_rows(root/"component/contrasts.csv")
    radio_labels = ["Transferred code", "Full-mission policy search", "Counterfactual slot fitting",
                    "Hand-rule refinement"]
    methods = ["transfer", "cem", "fork", "residual"]
    radio_values = [estimates(radio, {"contrast":m+"_minus_hand", "period":"8"},
                              ("low99375", "high99375")) for m in methods]
    motion_values = [
        estimates(motion, {"contrast":name, "period":"8"}, ("low975", "high975"))
        for name in ("trained_minus_compressed_with_hand", "hybrid_minus_fixed_mix_with_hand")
    ]
    motion_values.append(estimates(component, {"left":"learned_component", "right":"frequency_component"},
                                   ("lower975", "upper975")))
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.unicode_minus":True,
                         "axes.labelcolor":INK, "ytick.color":INK, "savefig.facecolor":"white"})
    fig = plt.figure(figsize=(8.4, 6.35), facecolor="white")
    fig.text(.032, .948, "Lander deliveries after 512 ticks", fontsize=17,
             fontweight="semibold", color=INK, va="center")
    handles = [Line2D([], [], color=c, marker=m, markersize=5.6, linewidth=1.6, label=l)
               for c, m, l in STYLES]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.992, .949), ncol=1,
               fontsize=8.9, frameon=False, handlelength=1.7, borderaxespad=0, labelspacing=.32)
    fig.add_artist(Line2D([.032, .977], [.896, .896], color=GRID, linewidth=.8,
                          transform=fig.transFigure))
    render_panel(fig, (.321, .563, .465, .207),
                 (.853, "Radio scheduling versus the tuned hand rule",
                  "Radio cohort · 192 maps, 10 navigators · 99.375% confidence intervals for four methods and two outcomes"),
                 radio_labels, radio_values, (-2.8, 1.4), [-2, -1, 0, 1],
                 "Difference in delivery (percentage points)")
    fig.add_artist(Line2D([.032, .977], [.474, .474], color=GRID, linewidth=.8,
                          transform=fig.transFigure))
    render_panel(fig, (.321, .144, .465, .192),
                 (.430, "Navigation with the same hand radio",
                  "Motion and component cohorts · 192 different maps each, six navigator seeds · 97.5% confidence intervals"),
                 ["Trained vs matched frequencies\nMotion cohort · standalone motor", "Learned vs fixed gate\nMotion cohort",
                  "Trained vs matched frequencies\nComponent cohort · inside fixed gate"],
                 motion_values, (-6, 29), [-5, 0, 5, 10, 15, 20, 25],
                 "Difference in delivery (percentage points)")
    fig.text(.032, .032, "A positive difference means the first policy delivered a larger share of the map’s targets.",
             color=MUTED, fontsize=8.8)
    output = output or root/"analysis/findings.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, metadata={"Title":"Lander deliveries after 512 ticks"})
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    print(make_figure(options.root, options.output))
