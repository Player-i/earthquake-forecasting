"""Discount small aftershock hazard for sparse, deep sequences."""
import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    deep = np.clip((x.depth.to_numpy(float) - 35) / 65, 0, 1)
    sparse = 3 / (2 + x.n3.to_numpy(float))
    scale = 1 - 0.6 * deep * sparse
    return combine(1 - (1 - small) ** scale, big)
