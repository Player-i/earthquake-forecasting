"""Restore ETAS persistence for rich sequences following large mainshocks."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    persistence, _ = separate(x[["etas3", "etas4"]].to_numpy(float))
    mag, n = x[["mag", "n3"]].to_numpy(float).T

    # At b=1, ten M3+ reports imply one expected M4+ mark. Weight that
    # evidence by rupture area relative to an M6 parent.
    rich = -np.expm1(-n / 10)
    weight = rich / (1 + 10.0 ** (6 - mag))
    return combine(small + weight * np.maximum(persistence - small, 0), big)
