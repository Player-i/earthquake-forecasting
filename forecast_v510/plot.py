"""Render the published step functions at their actual UTC boundaries."""
from pathlib import Path
from math import floor, ceil
import pandas as pd


def draw(states):
    ink, slate, grid, teal = "#152e42", "#466177", "#d7e1eb", "#006f69"
    first = pd.Timestamp("2020-01-01")
    last = pd.Timestamp("2026-01-01")
    days = (last-first).days
    lo = min(.9, floor(10*states[["v510", "repeat"]].min().min())/10)
    hi = max(1., ceil(10*states[["v510", "repeat"]].max().max())/10)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="718" '
           'viewBox="0 0 1024 718" role="img" aria-labelledby="title desc">',
           '<title id="title">V5.10 regional intensity multipliers</title>',
           '<desc id="desc">Factors applied to V5.4 in three Southern California '
           'catalogs from 2020 through 2025, one step every 30 days.</desc>',
           '<rect width="1024" height="718" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, value, size=15, color=ink, bold=False, anchor="start"):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{value}</text>')

    def line(x, y, x2, y2, color=grid, width=1, dash="none"):
        out.append(f'<path d="M{x:.2f} {y:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    text(32, 43, "How the forecast count changed over time", 28, bold=True)
    text(32, 74, "Each step multiplies V5.4 by a factor learned from earlier 30-day periods.", 18, slate)
    for left, label, color, dash in ((32, "Primary estimate", teal, "none"),
                                      (275, "Independent sample", "#b86927", "none"),
                                      (550, "Fixed 0.95 comparison", slate, "6 4")):
        line(left, 109, left+37, 109, color, 3, dash)
        text(left+47, 114, label)

    def x(day):
        return 148 + 824 * day/days

    for j, task in enumerate(("SCEDC_20", "SCEDC_25", "SCEDC_30")):
        table = states[states.dataset == task].sort_values("start")
        if len(table) != 74 or not (table.start.diff().iloc[1:] == 30).all():
            raise ValueError("Missing or misaligned periods")
        top = 146 + j * 164
        def y(v):
            return top + (hi-v)*124/(hi-lo)
        text(32, top+70, f"M{int(task[-2:])/10:.1f}", 18, ink, True)
        for year in range(2020, 2027):
            xp = x((pd.Timestamp(f"{year}-01-01")-first).days)
            line(xp, top, xp, top+124)
            if j == 2:
                text(xp, top+151, year, 14, slate, anchor="middle")
        for tick in range(round(lo*10), round(hi*10)+1):
            yp = y(tick/10)
            line(x(0), yp, x(days), yp)
            text(136, yp+5, f"{tick/10:.1f}", 14, slate, anchor="end")
        line(x(0), y(.95), x(days), y(.95), slate, 1.5, "6 4")
        for key, color, width in (("repeat", "#b86927", 2), ("v510", teal, 2.5)):
            path = f"M{x(0)} {y(1.)}"
            for i, value in enumerate(table[key]):
                path += f" V{y(value):.2f} H{x(min(30*(i+1),days)):.2f}"
            out.append(f'<path d="{path}" stroke="{color}" fill="none" stroke-width="{width}"/>')
    text(32, 668, "A factor of 0.8 reduces the expected count by 20% while preserving the location map.", 16)
    text(32, 695, "Revised SCEDC catalogs, 2020–2025. Both estimates use the same observations.", 15, slate)
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "results/v5.10"
    print(draw(pd.read_csv(folder / "benchmark/state.csv")), end="")
