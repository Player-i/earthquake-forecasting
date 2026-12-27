import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Shrink M4+ risk toward ETAS for large mainshocks with many reported aftershocks."""
    small, big = separate(p)
    mag, count, etas = x[["mag", "n3", "etas4"]].to_numpy(float).T
    # At b=1, ten M3+ reports correspond to one expected M4+ report.
    large = np.clip(mag - 5.0, 0.0, 1.0)
    weight = 0.75 * large * count / (count + 10)
    return combine(small, (1 - weight) * big + weight * etas)
