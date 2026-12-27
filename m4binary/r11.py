"""Discount M4+ odds after a confirmed large aftershock in a sparse burst."""

import numpy as np


def shift(x, p):
    # The catalogue maximum can be a foreshock. Use only magnitude thresholds
    # crossed by a post-origin event as a lower bound on the observed peak.
    peak = np.zeros(len(x))
    for m in range(4, 8):
        peak = np.where(x[f"n{m}"].to_numpy(float) > 0, m, peak)

    # Båth's typical gap is 1.2. Ramp from half strength there to full
    # strength at a peer, attenuating the effect in busy sequences.
    gap = x["mag"].to_numpy(float) - peak
    strength = np.clip(1.0 - gap / 2.4, 0.0, 1.0)
    concentration = 1.0 / np.sqrt(np.maximum(1.0, x["n3"].to_numpy(float)))
    discount = np.log(2.0) * strength * concentration
    return np.where((peak >= 4) & np.isfinite(discount), -discount, 0.0)
