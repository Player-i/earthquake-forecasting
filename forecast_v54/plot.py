"""Draw the paired benchmark intervals from summary.csv as a standalone SVG."""
import argparse
from math import ceil, floor
from pathlib import Path

import pandas as pd


LABELS = {
    "ComCat_25": "ComCat M2.5", "SCEDC_20": "SCEDC M2.0",
    "SCEDC_25": "SCEDC M2.5", "SCEDC_30": "SCEDC M3.0",
    "WHITE_06": "White M0.6", "SanJac_10": "San Jacinto M1.0",
    "SaltonSea_10": "Salton Sea M1.0",
}


def draw(table):
    scores = table[table.model == "v54"].set_index(["dataset", "reference"])
    paired = scores.xs("v52", level="reference").loc[list(LABELS)]
    relative = 100 * (paired[["gain", "low_180d", "high_180d"]] - 1)
    step = .5 if relative.high_180d.max() - relative.low_180d.min() < 4 else 1
    low = min(-1, floor(relative.low_180d.min()/step))
    high = max(1, ceil(relative.high_180d.max()/step))

    def pos(value):
        return 253 + 448*(value/step-low)/(high-low)

    ink, gray, teal = "#142f46", "#486176", "#006f69"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="562" '
           'viewBox="0 0 1056 562" role="img" aria-labelledby="title desc">',
           '<title id="title">Paired changes in earthquake forecast likelihood</title>',
           '<desc id="desc">V5.4 relative to V5.2. Horizontal lines give 95% intervals '
           'from 180-day block resampling. The right column uses adaptive ETAS as reference.</desc>',
           '<rect width="1056" height="562" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, value, size=16, color=ink, bold=False, anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{value}</text>')

    def line(x, y, end, bottom, color, width=1):
        out.append(f'<line x1="{x:.1f}" y1="{y}" x2="{end:.1f}" y2="{bottom}" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    text(30, 45, "How much did V5.4 change the forecast?", 29, bold=True)
    text(30, 77, "Likelihood per recorded earthquake, including the expected count penalty", 18, gray)
    text(30, 123, "California task", 16, gray, True)
    text(475, 123, "Change from V5.2", 16, gray, True, "middle")
    text(826, 123, "Change", 16, gray, True, "end")
    text(1025, 123, "vs. adaptive ETAS", 16, gray, True, "end")
    line(30, 137, 1025, 137, "#9bb1bf")
    for j in range(low, high + 1):
        x = pos(j*step)
        line(x, 145, x, 470, "#d7e3eb" if j else "#657886", 1 if j else 2)
        text(x, 491, f"{j*step:g}%", 14, gray, anchor="middle")
    for i, (key, label) in enumerate(LABELS.items()):
        y = 165 + i*48
        value, a, b = relative.loc[key]
        color = teal if value >= 0 else "#a54321"
        text(30, y+6, label, 17)
        line(pos(a), y, pos(b), y, color, 3)
        out.append(f'<circle cx="{pos(value):.1f}" cy="{y}" r="6.5" fill="{color}" '
                   'stroke="white" stroke-width="1.4"/>')
        text(826, y+6, f"{value:+.2f}%", 17, color, True, "end")
        gain = scores.loc[(key, "adaptive"), "gain"]
        text(1025, y+6, f"{gain:.3f}×", 17, ink, False, "end")
    text(30, 535, "Lines show pointwise 95% intervals from 180-day blocks. The seven tasks overlap.",
         16, gray)
    return "\n".join(out + ["</g>", "</svg>"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(draw(pd.read_csv(args.summary)), encoding="utf-8")
