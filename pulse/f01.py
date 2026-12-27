"""Persistent migration or bilateral expansion along a fault may load fresh patches.

Measure ordered displacement directions, expansion on a common axis through
the seed, and whether late motion continues or reverses earlier motion.
"""

import math

import numpy as np


NAMES = ("migration_coherence", "axial_expansion", "late_continuation")


def features(obs, env, radius):
    if len(obs) < 3:
        return (0.0, 0.0, 0.0)
    # Bound pair comparisons while preserving the seed and latest observation.
    if len(obs) > 32:
        obs = obs[np.linspace(0, len(obs) - 1, 32, dtype=int)]
    n = len(obs)
    t = obs[:, 0]
    z = obs[:, 2] + 1j * obs[:, 3]

    # Arrows point from earlier rows to later columns. Soften displacements
    # below 1.5 km and suppress nearly simultaneous pairs (15 minute scale).
    lag = np.maximum(t[None, :] - t[:, None], 0.0)
    weight = lag / (lag + 1.0 / 96.0)
    dz = z[None, :] - z[:, None]
    arrows = dz * (weight / np.hypot(np.abs(dz), 1.5))

    # Omit seed pairs here so a stationary, off-center cluster has no drift.
    pairs = math.comb(n - 1, 2) + 3
    coherence = abs(arrows[1:, 1:].sum()) / pairs

    # Squared directional cosines recognize both arms of a fault. A retreat
    # back toward the seed has the opposite sign to an expanding front.
    r = np.abs(z[1:])
    unit = z[1:] / np.hypot(r, 1.5)
    alignment = (unit[:, None].conj() * unit[None, :]).real ** 2
    dr = r[None, :] - r[:, None]
    expansion = (weight[1:, 1:] * alignment * dr / np.hypot(dr, 1.5)).sum() / pairs

    # Compare disjoint intervals i->j and k->l with t_j < t_k, allowing
    # i to be the seed. Prefix sums avoid enumerating quadruples. Give the
    # most weight to motion that persists to the end of the two-day window.
    prefix = np.cumsum(arrows.sum(axis=0))
    earlier = np.searchsorted(t, t, side="left")
    before = np.concatenate(([0j], prefix))[earlier]
    later = (arrows * (t[None, :] / 2.0)).sum(axis=1)
    continuation = np.vdot(before, later).real / (math.comb(n, 4) + 4)
    return (float(coherence), float(expansion), float(continuation))
