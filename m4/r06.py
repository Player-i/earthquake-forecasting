import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Temper high M4+ risk using the regularized fraction of M4+ aftershocks."""
    small, big = separate(p)
    n, m, age, start = x[["n3", "n4", "age", "start"]].to_numpy(float).T

    # Beta(2, 18) centers the M4+ fraction among M3+ events at b=1.
    fraction = (m + 2) / (n + 20)
    observed = np.log1p(age / 0.01)
    future = np.log1p(7 / (start + 0.01))
    risk = -np.expm1(-(n + 0.5) * np.log1p(fraction * future / (1 + observed)))
    weight = big**2 * (n - m) / (n + 20)
    return combine(small, big - weight * np.maximum(big - risk, 0))
