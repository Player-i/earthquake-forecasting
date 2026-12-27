"""Discounted point-process scores with conservative rate calibration."""

import numpy as np
from scipy.special import expit


def predict(history, ctx):
    n = history["n"]
    age = np.arange(n.size)[::-1]
    w = np.exp2(-age / 18.0)

    # Limit the influence of a single swarm or a very unlikely event.
    evidence = w @ (3.0 * np.tanh(history["dv"] / 3.0))
    share = 0.05 + 0.90 * expit(0.7 + 0.35 * evidence)

    # A common rate correction with 12 prior events at unit calibration.
    expected = share * history["v"] + (1.0 - share) * history["e"]
    robust = w / np.sqrt(1.0 + expected / 20.0 + n / 20.0)
    scale = (12.0 + robust @ n) / (12.0 + robust @ expected)

    # Ordinary empty windows are common for rare targets.
    excess = max(0.0, ctx["dry"] - np.exp(-ctx["rate"]))
    scale *= 1.0 - 0.20 * excess * min(1.0, ctx["quiet"] / 60.0)
    scale = float(np.clip(scale, 0.60, 1.40))
    return float(scale * share), float(scale * (1.0 - share))
