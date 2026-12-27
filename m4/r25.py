import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Boost conditional M3-only odds for unusually active small mainshocks."""
    small, big = separate(p)
    mag, n, age = x[["mag", "n3", "age"]].to_numpy(float).T

    # Båth's 1.2 magnitude gap and b=1 imply one M3+ per year at M4.2.
    # Prorate the count by the observed fraction of Omori exposure.
    annual = 10.0 ** (mag - 4.2)
    expected = annual * np.log1p(age / 0.01) / np.log1p(365 / 0.01)

    # Add one prior event and taper the excess as the parent grows.
    # Limit the odds boost to a doubling for swarm-like activity.
    ratio = (1 + n) / (1 + expected)
    factor = np.clip(ratio ** (1 / (1 + annual)), 1, 2)
    return combine(small * factor / (1 - small + small * factor), big)
