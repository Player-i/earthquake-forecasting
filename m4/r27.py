"""Add residual M4+ triggering from a peak above all reported aftershock bins."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, peak, start = x[["mag", "cat_maxmag", "start"]].to_numpy(float).T
    counts = x[["n3", "n4", "n5", "n6", "n7"]].to_numpy(float)
    # Published thresholds are rounded to tenths. The M7+ bin is open.
    extra = np.isfinite(peak) & np.any(
        (peak[:, None] >= np.arange(4, 8) - .05) & (counts[:, 1:] == 0), axis=1
    )

    # ETAS productivity relative to the mainshock, including known parents.
    bins = -np.diff(counts, axis=1, append=0)
    marks = np.arange(3, 8) + .3
    known = 1 + (bins * 10 ** (.8 * (marks - mag[:, None]))).sum(axis=1)
    relative = 10 ** (.8 * np.minimum(np.where(extra, peak, mag) - mag, 0))

    # One extra day of Omori decay for a possible foreshock. Cap the
    # added weekly hazard at the existing hazard even for a larger peak.
    t = start + .05
    decay = np.log1p(7 / (t + 1)) / np.log1p(7 / t)
    increment = np.where(extra, relative * decay / known, 0.)
    adjusted = np.where(extra, 1 - (1 - big) ** (1 + increment), big)
    return combine(small, adjusted)
