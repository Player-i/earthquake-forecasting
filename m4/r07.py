import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Discount sparse M3-only sequences but allow persistence after M6+."""
    small, big = separate(p)
    mag, mc, n, age = x[["mag", "mcat", "n3", "age"]].to_numpy(float).T
    # Approximate a year's count from Båth's gap and b=1, then prorate
    # by the observed fraction of Omori exposure.
    annual = 10.0 ** (mag - 1.2 - np.maximum(3.0, mc))
    expected = annual * np.log1p(age / 0.01) / np.log1p(365 / 0.01)
    deficit = np.maximum(expected - n, 0.0) / (expected + 1.0)
    large = np.clip((mag - 5.5) / 0.5, 0.0, 1.0)
    scale = 1.0 + (large - 2.0 * (1.0 - large) * deficit) / (n + 2.0)
    return combine(1.0 - (1.0 - small) ** scale, big)
