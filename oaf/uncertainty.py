"""Paired inference adapted from forecast_v523/inference.py at
036ca0b552a45c4dedbe0774b14c1ec6b448d29f. Retain seed 523 and use 20,000
draws instead of the original 10,000.
"""

import numpy as np


def components(issues):
    """Label each issue by the first row position in its connected component.

    Link intersecting USGS forecast circles when their target intervals
    [t0, t1) overlap. For weekly issues this requires starts < 7 days apart.
    V5.23 converts great-circle degrees to km using 111.12 km per degree.
    """
    start, end = issues[["t0", "t1"]].to_numpy(dtype=np.int64).T
    lat, lon = np.radians(issues[["reg_lat", "reg_lon"]].to_numpy(float)).T
    radius = issues["radius"].to_numpy(float)
    if ((end <= start).any() or (radius <= 0).any()
            or not np.isfinite([lat, lon, radius]).all()):
        raise ValueError("Invalid issue interval or forecast circle")

    labels = np.arange(len(issues))
    for i in range(len(issues)):
        h = (np.sin((lat[i] - lat) / 2)**2
             + np.cos(lat[i]) * np.cos(lat) * np.sin((lon[i] - lon) / 2)**2)
        km = 111.12 * np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))
        overlap = (start < end[i]) & (start[i] < end)
        linked = np.unique(labels[overlap & (km <= radius[i] + radius)])
        if len(linked) > 1:
            labels[np.isin(labels, linked)] = linked.min()
    return labels


def ci(delta, groups):
    """95% paired cluster bootstrap interval for exp(mean(log score gain)).

    Each delta is a candidate minus reference natural log score for one
    issue. Sample as many whole components as observed, with replacement.
    Divide by the number of sampled issues to give each issue equal weight.
    Exponentiate the percentile bounds of the bootstrap means.
    """
    delta = np.asarray(delta, dtype=float)
    groups = np.asarray(groups)
    if (delta.ndim != 1 or delta.shape != groups.shape or not delta.size
            or not np.isfinite(delta).all()):
        raise ValueError("Expected one finite paired difference per group label")
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    sums = np.bincount(index, weights=delta)
    k = len(sizes)
    rng = np.random.default_rng(523)
    means = np.empty(20_000)
    # Batch the same draw stream to bound memory for large panels.
    for first in range(0, len(means), 500):
        batch = means[first:first + 500]
        draw = rng.integers(k, size=(len(batch), k))
        batch[:] = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    lower, upper = np.exp(np.percentile(means, [2.5, 97.5]))
    return float(lower), float(upper)
