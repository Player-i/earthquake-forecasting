"""Two separated patches that keep firing together may signal ongoing rupture growth."""

import math

import numpy as np


NAMES = ("patch_split", "patch_fast_switch", "patch_coactivity")


def features(obs, env, radius):
    """Find two dense epicentral patches, then measure their joint activity."""
    if len(obs) < 4:
        return (0.0, 0.0, 0.0)

    # Include the seed in spatial support only. Sample adjacent pairs at
    # evenly spaced ranks so a regular alternation survives subsampling.
    xy = obs[:, 2:4]
    sites = xy
    if len(xy) > 32:
        starts = np.linspace(0, len(xy) - 2, 16, dtype=int)
        sites = xy[(starts[:, None] + np.arange(2)).ravel()]
    dx = sites[:, 0, None] - sites[:, 0]
    dy = sites[:, 1, None] - sites[:, 1]
    d2 = dx * dx + dy * dy

    # For each pair of centers, compare disks of radius 1/4 their separation
    # at the endpoints and midpoint. Require repeat support above the bridge
    # density on both sides. Suppress splits at location-error scales.
    r2 = d2 / 16.0
    near = (d2[:, None, :] <= r2[:, :, None]).sum(axis=2)
    # Squared distance to the midpoint is (di^2 + dj^2)/2 - dij^2/4.
    bridge = (d2[:, None, :] + d2[None, :, :] <= (10 * r2)[:, :, None]).sum(axis=2)
    support = np.maximum(near - 1 - bridge, 0)
    score = support * support.T * (d2 / (d2 + 16.0))
    i, j = divmod(int(score.argmax()), len(sites))
    split = 2.0 * math.sqrt(score[i, j]) / (len(sites) + 2)
    if split == 0.0:
        return (0.0, 0.0, 0.0)

    # Use all aftershocks in the two disjoint disks. Under random ordering
    # with fixed patch counts, any adjacent pair crosses with probability p.
    x, y = xy[1:].T
    a = (x - sites[i, 0]) ** 2 + (y - sites[i, 1]) ** 2 <= r2[i, j]
    b = (x - sites[j, 0]) ** 2 + (y - sites[j, 1]) ** 2 <= r2[i, j]
    keep = a | b
    t = obs[1:, 0][keep]
    label = a[keep]
    n = len(t)
    na = int(label.sum())
    p = 2.0 * na * (n - na) / (n * (n - 1))
    weight = 1.0 / (1.0 + 48.0 * np.diff(t))
    switches = label[1:] != label[:-1]
    excess = float(np.sum(weight * (switches - p))) / (2.0 + weight.sum())

    # Shared three-hour intervals distinguish persistent co-activation from
    # a single burst. Shrink the overlap fraction for few occupied intervals.
    bins = np.ceil(t * 8).astype(int) - 1
    active_a = np.bincount(bins[label], minlength=16) > 0
    active_b = np.bincount(bins[~label], minlength=16) > 0
    shared = (active_a & active_b).sum() / (2.0 + (active_a | active_b).sum())
    return (split, float(split * excess), float(split * shared))
