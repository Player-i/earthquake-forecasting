import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Tilt conditional M3-only odds by parent magnitude and observed productivity."""
    small, big = separate(p)
    mag, n, age = x[["mag", "n3", "age"]].to_numpy(float).T

    # Express productivity as a day-one count under Omori decay.
    exposure = np.log1p(age / 0.01) / np.log1p(1 / 0.01)
    sparse = 3 * exposure / (n + 3 * exposure)
    # Let larger parents support persistence across a wider range of counts.
    parent = np.tanh((mag - 5.75) / 0.5)
    weight = np.where(parent > 0, 10 / (10 + n), sparse)
    odds_ratio = np.exp2(parent * weight)
    adjusted = small * odds_ratio / (1 - small + small * odds_ratio)
    return combine(adjusted, big)
