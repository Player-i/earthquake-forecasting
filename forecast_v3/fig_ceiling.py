"""Figure for the step-1 ceiling report: held-out vs hindsight gain over ETAS by model size, and which catalog
information carries the held-out gain. Reads the sweep's CSVs; called from a cell with the figure-style
helpers already loaded (apply_figure_style, panel_letter, set_frame)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def draw(cap_csv, abl_csv, out_png, best_cv, apply_figure_style, panel_letter):
    apply_figure_style(sizes=(9, 8, 7))
    cap = pd.read_csv(cap_csv)
    abl = pd.read_csv(abl_csv)
    from matplotlib.ticker import NullFormatter, FixedLocator
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.75))
    # a: capacity sweep
    lab = {"constant only": "Constant", "C1 small": "Small", "C2 medium": "Medium", "C3 large": "Large",
           "C4 memorizer": "Memorizer"}
    x = np.arange(len(cap))
    a1.axhline(5.0, color="#B23A48", lw=1.0, ls="--")
    a1.text(-0.3, 5.0 * 1.07, "5x target", color="#B23A48", va="bottom", ha="left", fontsize=7)
    a1.axhline(1.0, color="0.6", lw=0.8)
    a1.plot(x, cap.insample, "o-", color="0.55", ms=4, lw=1.2, label="Years it was fitted on")
    cvx = x[np.isfinite(cap.cv)]
    a1.plot(cvx, cap.cv[np.isfinite(cap.cv)], "o-", color="#1F5A99", ms=5, lw=1.8, label="Years it never saw")
    a1.set_yscale("log")
    a1.set_ylim(0.9, 9.0)
    a1.yaxis.set_major_locator(FixedLocator([1, 2, 5]))
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_yticklabels(["1x", "2x", "5x"])
    a1.set_xticks(x)
    a1.set_xticklabels([lab.get(m, m) for m in cap.model], rotation=0)
    a1.set_xlim(-0.4, x[-1] + 0.4)
    a1.set_ylabel("Gain per M6+ quake over ETAS")
    a1.set_xlabel("Model size")
    a1.set_title("Size helps only in hindsight", loc="left")
    a1.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=7)
    panel_letter(a1, "a")
    # b: ablations (held out)
    names = {"ETAS internals": "ETAS's own rates", "recent nearby quakes": "Recent nearby quakes",
             "long-term local": "Long-term local setting", "global activity": "Worldwide activity"}
    rows = [("All catalog features", best_cv)] + [(names.get(r.only, r.only), r.cv) for r in abl.itertuples()]
    y = np.arange(len(rows))[::-1]
    vals = np.array([v for _, v in rows])
    a2.axvline(1.0, color="0.6", lw=0.8)
    a2.hlines(y, 1.0, vals, color="#1F5A99", lw=2.0)
    a2.plot(vals, y, "o", color="#1F5A99", ms=5)
    for yy, v in zip(y, vals):
        a2.text(max(v, 1.0) + 0.008, yy, f"{v:.2f}x", va="center", ha="left", fontsize=7)
    a2.set_yticks(y)
    a2.set_yticklabels([n for n, _ in rows])
    a2.set_xlim(0.93, max(vals) + 0.07)
    a2.set_xlabel("Held-out gain per M6+ quake over ETAS")
    a2.set_title("Most of it is recent nearby quakes", loc="left")
    panel_letter(a2, "b", dx=-0.62)
    fig.savefig(out_png)
    return fig
