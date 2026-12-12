"""Figure for the head-to-head comparison.   Run:  python -m bench.plot_compare"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEW, OLD = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated pair)


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=6)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def crossing(x, y, level):
    y = np.asarray(y)
    i = int(np.flatnonzero(y >= level)[0])
    f = (level - y[i - 1]) / (y[i] - y[i - 1])
    return float(np.exp(np.log(x[i - 1]) + f * np.log(x[i] / x[i - 1])))


def main(src="bench/compare_cmn3.json", out="bench/compare.png"):
    r = json.load(open(src))
    x = np.asarray(r["amplitude_mm"])
    alpha = r["alpha"]
    tp, cm = r["true_precursor"], r["common_mode_artifact"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    style(ax)
    old, new = np.asarray(tp["paper SNR"]) * 100, np.asarray(tp["PMF"]) * 100
    ax.plot(x, old, color=OLD, lw=2, solid_capstyle="round")
    ax.plot(x, new, color=NEW, lw=2, solid_capstyle="round")
    for y, c in ((old, OLD), (new, NEW)):
        x50 = crossing(x, y, 50)
        ax.plot([x50], [50], "o", ms=8, color=c, mec="white", mew=2, zorder=5)
        ax.annotate(f"{x50:.2f} mm", (x50, 50), xytext=(8, -14), textcoords="offset points",
                    color=INK, fontsize=9)
    ax.text(0.33, 80, "New detector (PMF)", color=INK, fontsize=10, ha="right")
    ax.text(5.2, 30, "Paper's method", color=INK, fontsize=10, ha="left")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0, 102)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("Precursor size (mm of motion at the closest station)", color=INK2, fontsize=9)
    ax.set_ylabel("Windows flagged (%)", color=INK2, fontsize=9)
    ax.set_title("Finds a real precursor", loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.04, f"Detection rate at a {alpha * 100:g}% false-alarm rate", transform=ax.transAxes,
            color=INK2, fontsize=9)

    ax = axes[1]
    style(ax)
    old, new = np.asarray(cm["paper SNR"]) * 100, np.asarray(cm["PMF"]) * 100
    ax.plot(x, np.maximum(old, 1e-3), color=OLD, lw=2, solid_capstyle="round")
    ax.plot(x, np.maximum(new, 1e-3), color=NEW, lw=2, solid_capstyle="round")
    ax.axhline(alpha * 100, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(19, alpha * 100 * 1.3, f"target false-alarm rate ({alpha * 100:g}%)", color=INK2, fontsize=8.5,
            ha="right")
    ax.text(0.9, 25, "Paper's method", color=INK, fontsize=10, ha="right")
    ax.text(6, alpha * 100 * 0.5, "New detector (PMF)", color=INK, fontsize=10, ha="center", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0.03, 130)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("Size of a network-wide (common-mode) artifact (mm)", color=INK2, fontsize=9)
    ax.set_ylabel("Windows flagged (%)", color=INK2, fontsize=9)
    ax.set_title("Fooled by network-wide noise", loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.04, "False detections when only common-mode motion is added", transform=ax.transAxes,
            color=INK2, fontsize=9)

    fig.text(0.01, 0.005, "Synthetic data: 60 quakes, 2,000 station series, 60 days, 3 mm common-mode "
             "noise; 20,000 trial windows per point. Paper's method shown with its stronger statistic (SNR).",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
