"""A growing load on the rim may precede activity moving toward the seed.

Without focal mechanisms, the load is an unsigned stress proxy. A short lag
and a common azimuth give additional evidence of inward propagation.
"""

import numpy as np


NAMES = ("rim_load", "rim_load_change", "inward_lag", "inward_alignment")


def features(obs, env, radius):
    events = obs[1:]
    dist = np.hypot(events[:, 2], events[:, 3])
    outer = dist >= 0.65 * radius
    rim = events[outer]
    if len(env):
        rim = np.concatenate((rim, env))
        if len(rim) > len(env):
            rim = rim[np.argsort(rim[:, 0], kind="stable")]
    if not len(rim):
        return (0.0,) * len(NAMES)

    # Moment over cubed hypocentral distance, relative to M3 at 10 km.
    # Soften at a magnitude-dependent rupture scale to bound large sources.
    t, mag, x, y, depth = rim.T
    r = np.hypot(x, y)
    scale = 10.0 ** (0.5 * (mag - 3.0))
    d = np.sqrt(r * r + (depth - obs[0, 4]) ** 2 + (0.5 * scale) ** 2)
    load = (10.0 * scale / d) ** 3
    early = t <= 1.0
    total = np.log1p(load.sum())
    change = np.log1p(load[~early].sum()) - np.log1p(load[early].sum())

    core = events[~outer]
    if not len(core):
        return total, change, 0.0, 0.0

    # Sum six-hour exponential kernels on either side of each core event.
    # Separate insertion points exclude simultaneous events in both sums.
    u = core[:, 0]
    left = np.searchsorted(t, u, side="left")
    right = np.searchsorted(t, u, side="right")
    past = load * np.exp(4.0 * t)
    future = load * np.exp(-4.0 * t)
    decay = np.exp(-4.0 * u)
    before = np.r_[0.0, np.cumsum(past)][left] * decay
    after = np.r_[np.cumsum(future[::-1])[::-1], 0.0][right] / decay

    # Shrink sparse responses and saturate the influence of any one burst.
    denom = len(core) + 1.0
    lag = np.sum(before / (1 + before) - after / (1 + after)) / denom
    # Dot product with the preceding load vector. Soften the core bearing
    # near the epicenter, where azimuth is poorly determined.
    vx = np.r_[0.0, np.cumsum(past * x / r)][left] * decay
    vy = np.r_[0.0, np.cumsum(past * y / r)][left] * decay
    norm = np.hypot(dist[~outer], 0.15 * radius)
    aligned = (vx * core[:, 2] + vy * core[:, 3]) / norm
    alignment = np.sum(aligned / (1 + before)) / denom
    return total, change, lag, alignment
