"""Figure: precursors planted in the paper's real records, every method on the same samples."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEW, OLD, CRT, TUNED, ROB = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
W = REPO_ROOT + "/fastprecursor/realdata/work"
CRITICS = "critics, as their code runs (>=3 far stations)"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=6)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def at50(x, y):
    y = np.asarray(y)
    i = np.flatnonzero(y >= 0.5)[0]
    return float(x[i - 1] + (0.5 - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))


def main(out=REPO_ROOT + "/fastprecursor/realdata/real_vs_paper.png"):
    r = json.load(open(f"{W}/real_results.json"))
    c = json.load(open(f"{W}/cme_results.json"))[CRITICS]
    v = json.load(open(f"{W}/pmfv_results.json"))
    rb = json.load(open(f"{W}/robust_curves.json"))
    nt = json.load(open(REPO_ROOT + "/fastprecursor/realdata/work_noto/noto_results.json"))
    mw0 = np.asarray(r["true_precursor"]["mw"])
    series = [   # name, color, mw grid, detection
        ("Paper's method", OLD, mw0, r["true_precursor"]["detection"]["paper SNR"]),
        ("Critics' filter", CRT, mw0, c["curves"]["detection"]["SNR"]),
        ("PMF, last version", TUNED, np.asarray(v["mw"]), v["variants"]["uniform_sid0_rms"]["detection"]),
        ("PMF, robust", ROB, np.asarray(rb["mw"]), rb["det"]["Huber c=2"]),
        ("PMF, robust + Noto 2024", NEW, np.asarray(nt["mw"]), nt["7_det"]["rank-Gaussianized"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    style(ax)
    for name, col, x, y in series:
        x50 = at50(x, y)
        ax.plot(x, np.asarray(y) * 100, color=col, lw=2, label=f"{name}  Mw {x50:.2f}")
        ax.plot([x50], [50], "o", ms=7, color=col, mec="white", mew=2, zorder=5)
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), frameon=True, fontsize=8.5,
                    handlelength=1.3, borderpad=0.6)
    leg.get_frame().set_edgecolor("white")
    for t in leg.get_texts():
        t.set_color(INK)
    ax.set_xlim(5.8, 7.35)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Size of the planted precursor, same on every earthquake (moment magnitude)",
                  color=INK2, fontsize=9)
    ax.set_ylabel("Windows flagged (%)", color=INK2, fontsize=9)
    ax.set_title("Finds a precursor planted in real GPS records", loc="left", color=INK, fontsize=12,
                 fontweight="bold", pad=22)
    ax.text(0, 1.04, "Detection at a 0.1% false-alarm rate (dots: 50%)", transform=ax.transAxes,
            color=INK2, fontsize=9)

    ax = axes[1]
    style(ax)
    amp = np.asarray(r["common_mode_artifact"]["amplitude_mm"])
    old = np.asarray(r["common_mode_artifact"]["false_alarm"]["paper SNR"]) * 100
    crt = np.asarray(c["curves"]["false_alarm"]["SNR"]) * 100
    new = np.full(len(amp), v["variants"]["uniform_sid0_rms"]["null_rate_at_threshold_on_trials"] * 100)
    ax.plot(amp, np.maximum(old, 1e-3), color=OLD, lw=2)
    ax.plot(amp, np.maximum(crt, 1e-3), color=CRT, lw=2)
    ax.plot(amp, new, color=NEW, lw=2)
    ax.axhline(0.1, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(3.0, 25, "Paper's method", color=INK, fontsize=10, ha="right")
    ax.text(0.3, 0.2, "Critics' filter", color=INK, fontsize=10, ha="center", va="bottom")
    ax.text(5, 0.04, "PMF (every version)", color=INK, fontsize=10, ha="center", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0.02, 130)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("Size of planted network-wide (common-mode) motion (mm)", color=INK2, fontsize=9)
    ax.set_ylabel("Windows flagged (%)", color=INK2, fontsize=9)
    ax.set_title("Fooled by network-wide motion", loc="left", color=INK, fontsize=12,
                 fontweight="bold", pad=22)
    ax.text(0, 1.04, "False alarms from common-mode motion alone (dashed: target)", transform=ax.transAxes,
            color=INK2, fontsize=9)

    fig.text(0.01, 0.005,
             "Real NGL 5-minute GPS data for the paper's 90 earthquakes (3,026 station records); signals planted into "
             "20,000 random null samples. Paper's method and critics' filter scored with SNR.\n"
             "PMF, last version: common mode fitted jointly, no multipath filter, daily-scatter weights. Robust: each "
             "earthquake's score standardized by its own null and clipped (Huber, c = 2).\n"
             "Robust + Noto 2024: the Mw 7.5 Noto earthquake added (28 NGL stations), earthquakes combined by "
             "rank-Gaussianized scores.", color=INK2, fontsize=7.8, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=3)
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
