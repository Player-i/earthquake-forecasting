"""Paired comparisons on the frozen V5.31 set of longer-lag issues."""
import math

import numpy as np
import pandas as pd

from forecast_v530.joint import categories, compare


def scalar_gain(frame):
    """Rebuild the primary estimate from issue fields and counts alone."""
    def log_mass(p3, p4, category):
        masses = [max(1e-6, x) for x in (1-p3, p3-p4, p4)]
        return math.log(masses[category]/math.fsum(masses))

    diffs = []
    for _, pair in frame.groupby("vid"):
        a, b = pair.sort_values("threshold").itertuples()
        rate = 2 + math.log((a.d + .05)/.05)
        exposure = math.log((a.s + .05 + 7)/(a.s + .05))
        q0 = 10**(min(4., max(3., a.mcat))-4)
        share = (b.n + q0 + .1)/(a.n + 2)
        p3 = 1 - (rate/(rate+exposure))**(a.n+.25)
        p4 = 1 - (rate/(rate+share*exposure))**(a.n+.25)
        category = int(a.y) + int(b.y)
        diffs.append(log_mass((a.p+p3)/2, (b.p+p4)/2, category)
                     - log_mass(a.p, b.p, category))
    return math.exp(math.fsum(diffs)/len(diffs))


def summarize(frame):
    """Score V5.29 prepare() output, with nominal lag in days."""
    keys = ["vid", "component", "t0", "lat", "lon", "radius", "lag", "d", "s", "mcat"]
    if (frame.empty or not frame.panel.eq("all").all() or not frame.days.eq(7).all()
            or frame[keys].isna().any().any() or frame.duplicated(["vid", "threshold"]).any()
            or not frame.threshold.isin([3, 4]).all() or not frame.y.isin([0, 1]).all()
            or not frame.gamma.between(0, 1).all()
            or not frame.lag.between(7, 180, inclusive="right").all()
            or (frame.lag < frame.d).any() or (frame.lag > frame.s).any()):
        raise ValueError("Invalid V5.31 issue, timing or outcome")
    a, b = [frame[frame.threshold == m].sort_values("vid").reset_index(drop=True)
            for m in (3, 4)]
    if not a[keys].equals(b[keys]) or (a.y < b.y).any():
        raise ValueError("Incomplete or inconsistent threshold pairs")

    rows = []
    for stratum, mask in (("all", a.lag > 7), ("le28", a.lag <= 28), ("gt28", a.lag > 28)):
        if not mask.any():
            continue
        x, z = a[mask], b[mask]
        groups = x.component
        y = x.y.to_numpy(int) + z.y.to_numpy(int)

        def record(target, model, p, ref, outcome):
            # compare() calls the candidate "blend" for all comparisons.
            row, = compare({"blend": p, "usgs": ref}, outcome, groups)
            rows.append(dict(stratum=stratum, target=target, model=model,
                             m3_hits=int(x.y.sum()), m4_hits=int(z.y.sum()),
                             ceiling=math.exp(-row["reference_mean_log"]), **row))

        ref = categories(x.p.to_numpy(), z.p.to_numpy())
        for model in ("blend", "nested", "old_blend", "gamma"):
            key = "nested" if model in ("blend", "nested") else "gamma"
            p3, p4 = [((f[key]+f.p)/2 if model.endswith("blend") else f[key]).to_numpy()
                      for f in (x, z)]
            if key == "nested":
                record("joint", model, categories(p3, p4), ref, y)
            for label, f, prob in [("M3", x, p3), ("M4", z, p4)]:
                record(label, model, prob, f.p.to_numpy(), f.y.to_numpy(int))

    result = pd.DataFrame(rows)
    primary, = result.query("stratum=='all' and target=='joint' and model=='blend'").gain
    if not math.isclose(primary, scalar_gain(frame), rel_tol=1e-10):
        raise ValueError("Independent scalar gain disagrees with primary estimate")
    return result
