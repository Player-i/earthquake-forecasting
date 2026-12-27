import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Reduce deep-source M4+ hazard in proportion to the M3-only share."""
    small, big = separate(p)
    depth, n3, n4 = x[["depth", "n3", "n4"]].to_numpy(float).T
    # Transition around 70 km, the onset of intermediate-depth seismicity.
    z = np.maximum(np.nan_to_num(depth, nan=0.), 0.) / 70.
    deep = z**4 / (1. + z**4)
    scale = 1. - .75 * deep * (n3 - n4) / n3
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-big))
    return combine(small, adjusted)
