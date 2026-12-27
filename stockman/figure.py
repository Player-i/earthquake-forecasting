"""Render matched comparisons on the official SCEDC test window."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"results/stockman"
INK = "#132d40"
GRAY = "#526875"
TEAL = "#007a71"
BLUE = "#3269aa"
GOLD = "#ab520e"
PAIRS = [(3, 3), (3, 2.5), (3, 2), (4, 3), (4, 2)]


def draw():
    data = pd.read_csv(OUT/"comparisons.csv")
    x = data.loc[(data.period == "official") & (data.cut == data.ref_cut)
                 & (data.model == "climbed")].set_index(["target", "cut", "reference"])
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 6.3), facecolor="white")
    fig.subplots_adjust(left=.195, right=.965, bottom=.235, top=.70, wspace=.24)
    fig.text(.036, .931, "SOUTHERN CALIFORNIA     /     SCEDC     /     2014–2019",
             fontsize=11, color=TEAL, weight="bold")
    fig.text(.034, .85, "How much did the 30-round model gain?", color=INK, weight="bold", fontsize=24)
    fig.text(.036, .794, "Change in likelihood per target earthquake. Each comparison uses the same event history on both sides.",
             color=GRAY, fontsize=12)
    ys = np.array([4.3, 3.3, 2.3, .95, -.05])
    for j, (ax, name, title, color) in enumerate(zip(
            axes, ["etas", "calibrated", "initial"],
            ["vs standard ETAS", "vs recalibrated ETAS", "vs starting model"],
            [BLUE, TEAL, GOLD])):
        rows = x.loc[[(a,b,name) for a,b in PAIRS]]
        g, low, high = [100*(rows[k].to_numpy()-1) for k in ("gain", "lo2", "hi2")]
        low_lim, high_lim = min(0., low.min()), max(0., high.max())
        pad = max(high_lim-low_lim, 1.)*.08
        ax.set_xlim(low_lim-pad, high_lim+pad)
        ax.set_ylim(-.6, 5.)
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=12, loc="left")
        ax.axvline(0, color="#7b909c", lw=1.1, zorder=1)
        ax.axhline(1.66, color="#d9e1e5", lw=1, clip_on=False)
        ax.grid(axis="x", color="#e7edf0", lw=.9)
        ax.set_axisbelow(True)
        ax.errorbar(g, ys, xerr=[g-low, high-g], fmt="o", markersize=7,
                    color=color, ecolor=color, lw=2, capsize=3.7, capthick=1.5)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{v:g}%"))
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=GRAY, labelsize=10, length=0, pad=8)
        for k, (y, value) in enumerate(zip(ys, g)):
            ax.text(value, y+.21, f"{value:+.1f}%", fontsize=10.5, weight="bold", color=color, ha="center")
            if j == 0:
                a, b = PAIRS[k]
                ax.text(-.75, y, f"M{a}+", color=INK, weight="bold", va="center", fontsize=12,
                        transform=ax.get_yaxis_transform())
                ax.text(-.39, y, f"M{b:.1f}+", color=GRAY, va="center", fontsize=12,
                        transform=ax.get_yaxis_transform())
        if j == 0:
            for xpos, text in [(-.75, "Target"), (-.39, "History")]:
                ax.text(xpos, 1.055, text, fontsize=11.5, color=INK, weight="bold", transform=ax.transAxes)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.036, .107, "Points show the estimated change. Lines show paired 95% intervals from resampling 60-day blocks. Zero indicates a tie.",
             fontsize=10.8, color=INK)
    fig.text(.036, .055, "There were 2,063 M3+ reports, including 195 M4+ reports. The same events appear in several rows. This is a retrospective replay.",
             fontsize=10.8, color=GRAY)
    fig.savefig(OUT/"official.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
