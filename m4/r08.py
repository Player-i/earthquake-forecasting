import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Raise M4+ hazard for excess secondary triggering relative to the mainshock."""
    small, big = separate(p)
    mag, mc, n3, n4, n5 = x[["mag", "mcat", "n3", "n4", "n5"]].to_numpy(float).T

    # ETAS productivity at each bin's lower edge, in M4 source units.
    step = 10.0 ** 0.8
    main = step ** (mag - 4)
    secondary = (n4 - n5) + step * n5

    # Remove the typical secondary contribution given the M3+ count
    # under Gutenberg–Richter b=1 with a completeness threshold.
    floor = np.maximum(mc, 3.0)
    expected4 = n3 * 10.0 ** np.minimum(floor - 4, 0)
    expected5 = n3 * 10.0 ** np.minimum(floor - 5, 0)
    typical = (expected4 - expected5) + step * expected5
    scale = 1 + np.maximum(secondary - typical, 0) / (main + typical)
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-big))
    return combine(small, adjusted)
