"""Draw the observed paired recovery fractions without interpolating lag bins."""
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "results/v5.3"


def svg(root=BASE):
    with (root / "curves.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and r["detector"] == "phase"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 542" role="img">',
           '<title>Recovery of injected signals by PhaseNet on four held-out sequences</title>',
           '<desc>Week-earlier recovery is near 70 percent. Post-event recovery is zero '
           'in the first minute and 29 percent at ten to twenty minutes.</desc>',
           '<rect width="1080" height="542" fill="#f7f9fb"/>',
           '<g font-family="system-ui, sans-serif" fill="#132942">']

    def label(x, y, value, size=18, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{value}</text>')

    label(40, 49, "Recovery of injected signals after a larger earthquake", 30, 700)
    label(40, 82, "PhaseNet   /   4 held-out California sequences   /   384 matched trials per interval", 19)
    for x, color, text in [(40, "#60768f", "Same stations one week earlier"),
                           (428, "#007967", "After the earthquake")]:
        out.append(f'<rect x="{x}" y="107" width="17" height="17" rx="3" fill="{color}"/>')
        label(x+26, 122, text, weight=600)
    for tick in range(0, 101, 25):
        y = 438 - 2.65*tick
        out.append(f'<path d="M96 {y} H1042" stroke="#ccd6e0" fill="none"/>')
        label(80, y+6, f"{tick}%", 16, anchor="end")
    for i, (start, title) in enumerate(zip([10, 30, 60, 180, 600],
                                           ["10–30 s", "30–60 s", "1–3 min", "3–10 min", "10–20 min"])):
        center = 190 + 189*i
        label(center, 471, title, 18, 600, "middle")
        for j, (role, color) in enumerate([("control", "#60768f"), ("post", "#007967")]):
            selected = [r for r in rows if int(r["bin_start"]) == start and r["background"] == role]
            n = sum(int(r["n"]) for r in selected)
            if n != 384:
                raise ValueError("Unexpected denominator")
            value = 100 * sum(int(r["recovered"]) for r in selected)/n
            top = 438 - 2.65*value
            x = center - 66 + j*71
            out.append(f'<rect x="{x}" y="{top:.2f}" width="61" height="{438-top:.2f}" fill="{color}"/>')
            label(x+30.5, round(top-9, 2), f"{value:.1f}%", 16, 650, "middle")
    label(40, 516, "A recovery requires two new station picks. Windows overlap and share the same signal templates.", 17)
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (BASE / "recovery.svg").write_text(svg())
