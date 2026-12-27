"""Larger shocks returning to a previously active rupture may signal continued
loading. Separate returns near the seed from persistent secondary patches.
"""

import numpy as np


NAMES = ("seed_rupture_overlap", "off_seed_returns", "return_mag_excess")


def _scale_sq(magnitude):
    # Approximate rupture length in km, broadened by 3 km for relocation error.
    return 9.0 + 10.0 ** (magnitude - 3.6)


def features(obs, env, radius):
    shocks = obs[1:]
    mag = shocks[:, 1]
    dist_sq = shocks[:, 2] ** 2 + shocks[:, 3] ** 2
    seed = 1.0 / (1.0 + dist_sq / _scale_sq(obs[0, 1]))
    # Give larger arrivals more weight without letting one dominate a swarm.
    excess = np.clip(mag - 2.95, 0.0, 2.0)
    weight = 1.0 + excess
    overlap = np.dot(weight, seed) / weight.sum()
    if len(shocks) == 1:
        return float(overlap), 0.0, 0.0

    # Retain the strongest arrivals in dense sequences. Each column is a
    # candidate earlier source. Its magnitude alone sets the spatial scale.
    if len(shocks) > 32:
        keep = np.argsort(-mag, kind="stable")[:32]
        shocks = shocks[keep]
        seed, excess, weight = seed[keep], excess[keep], weight[keep]
    time, mag, x, y = shocks[:, :4].T
    separation_sq = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
    lag_hours = np.maximum(time[:, None] - time, 0.0) * 24.0
    # Smoothly discount immediate repeats and exclude simultaneous pairs.
    support = lag_hours / (1.0 + lag_hours)
    support /= 1.0 + separation_sq / _scale_sq(mag)
    best = support.max(axis=1)
    secondary = np.dot(weight, best * (1.0 - seed)) / (weight.sum() + 2.0)

    # Shrunk covariance measures whether larger arrivals preferentially
    # revisit known sources. Uniformly close or distant sequences score zero.
    revisit = np.maximum(seed, best)
    enrichment = np.dot(excess - excess.mean(), revisit) / (len(shocks) + 2.0)
    return float(overlap), float(secondary), float(enrichment)
