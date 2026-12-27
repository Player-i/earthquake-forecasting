"""Pool low M4+ estimates toward ETAS when both magnitude bands are active."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, n, m, etas = x[["mag", "n3", "n4", "etas4"]].to_numpy(float).T

    # Poisson resampling probability of at least one M4+ report, times
    # the chance that a randomly drawn M3+ report is below M4.
    mixed = -np.expm1(-m) * (n - m) / n
    parent = 1 / (1 + 10.0 ** (5.5 - mag))

    # At b=1, ten reports imply one expected M4+ event. Give the
    # physical prior most influence near that transition.
    credibility = n / (n + 10)
    weight = parent * mixed * 4 * credibility * (1 - credibility)
    return combine(small, big + weight * np.maximum(etas - big, 0))
