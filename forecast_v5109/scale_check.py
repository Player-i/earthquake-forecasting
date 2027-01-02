"""Synthetic-only V5.109 full-scale numerical/performance stress check.

Run from repository root: python -m forecast_v5109.scale_check
No external data files, network calls, or assessment values are used. All
records, native cell selection, calibration counts and probabilities are
invented deterministically for this exercise. Output contains only aggregate
verification, timing and process peak-RSS statistics; no individual records,
probabilities, spatial keys or per-cell details are emitted.
"""
from collections import Counter, defaultdict
import math
import resource
from time import perf_counter

import numpy as np

from forecast_v5108.prepare import U, group
from forecast_v5109 import run, score


def main():
    t0 = perf_counter()
    rng = np.random.default_rng(123987)
    # Artificial native 2-degree lattice; choose exactly 12,677 cells.
    cells = [(x * U, y * U) for x in range(-180, 180, 2)
             for y in range(-90, 90, 2)]
    chosen = sorted(rng.choice(len(cells), 12677, replace=False))
    cells = [cells[int(i)] for i in chosen]
    keys = [(x, y, m) for x, y in cells for m in range(31)]
    raw = [(1 + (i % 11)) * (0.85 ** (i % 31)) for i in range(len(keys))]
    total = math.fsum(raw)
    p = dict(zip(keys, (v / total for v in raw)))
    # Independently implement V5.109's allocation formula for a synthetic
    # calibration sample. Geographic grouping uses the frozen function, not
    # any actual geographic eligibility mask or source map.
    mg = {k: group(k, 2 * U) for k in keys}
    groups = sorted(set(mg.values()))
    gbase = defaultdict(float)
    for k, v in p.items():
        gbase[mg[k]] += v
    hist = Counter(mg[keys[int(x)]]
                   for x in rng.choice(len(keys), 164, replace=True))
    candidate = {k: v * (0.5 + 0.5 * (hist[mg[k]] / 164) / gbase[mg[k]])
                 for k, v in p.items()}
    quarter = {k: v * (0.75 + 0.25 * (hist[mg[k]] / 164) / gbase[mg[k]])
               for k, v in p.items()}
    arms = {"baseline": p, "candidate": candidate, "quarter": quarter}
    # Five wholly invented future reports on four active days, including
    # a repeated native mark count in a single cell.
    days = [Counter() for _ in range(30)]
    ks = [keys[int(x)] for x in rng.choice(len(keys), 4, replace=False)]
    for day, k, n in zip([0, 7, 14, 29], ks, [2, 1, 1, 1]):
        days[day][k] = n
    mean = 164 / 1827
    t1 = perf_counter()
    primary = score.compute(arms, days, mean, width=2 * U)
    t2 = perf_counter()
    checked = run.independently_verify(primary, arms, days, mean)
    t3 = perf_counter()
    print("SYNTHETIC_ONLY", {
        "bins": len(keys), "cells": len(cells), "reports": 5,
        "setup_s": round(t1 - t0, 3), "primary_s": round(t2 - t1, 3),
        "decimal_both_s": round(t3 - t2, 3), "total_s": round(t3 - t0, 3),
        "peak_rss_MiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "verified": checked,
        "combined_advancement": primary["gates"]["combined_advancement"],
    })


if __name__ == "__main__":
    main()
