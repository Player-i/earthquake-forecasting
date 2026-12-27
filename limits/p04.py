"""Shrink persistent rate errors toward a fixed V3-heavy forecast."""

import math

import numpy as np


def predict(history, ctx):
    v, e = 0.82, 0.18
    n = history["n"][-24:]
    if not n.size:
        return v, e

    mu = v * history["v"][-24:] + e * history["e"][-24:]
    days = history["days"][-24:]
    age = np.cumsum(days[::-1])[::-1] - days
    w = np.exp2(-age / 180.0)

    # Bound the influence of one swarm or one badly forecast active month.
    # Keep zeros informative when the target has a low background rate.
    w *= 30.0 / (30.0 + mu)
    err = n - mu
    bound = 3.0 * np.sqrt(1.0 + mu)
    residual = np.clip(err, -bound, bound)
    net = float(w @ residual)
    correction = net / (16.0 + float(w @ mu))

    # A correction is more credible when the errors repeatedly agree.
    # Subtract the largest contribution so one block cannot show persistence.
    sign = np.sign(net)
    aligned = w * np.maximum(sign * residual, 0.0)
    repeated = (aligned.sum() - aligned.max()) / (1.0 + float(w @ np.abs(residual)))

    # Compare the latest month to the disjoint remainder of the year.
    # Use the higher magnitude band to reduce sensitivity to reporting changes.
    recent = ctx["high30"]
    background = max(0.0, ctx["high365"] - recent) * (30.0 / 335.0)
    activity = math.tanh(math.log((recent + 6.0) / (background + 6.0)))

    # Estimate how surprising the ongoing gap is in units of target waiting
    # time. Frequent empty months lengthen that scale for clustered catalogs.
    rate = min(ctx["rate"], -math.log(max(0.02, ctx["dry"])))
    gap = math.tanh(ctx["quiet"] * rate / 30.0 - 1.0)
    confirmation = sign * (0.12 * activity - 0.10 * gap)
    gain = 0.25 + 0.55 * repeated + confirmation
    scale = math.exp(0.35 * math.tanh(gain * correction / 0.35))
    return float(v * scale), float(e * scale)
