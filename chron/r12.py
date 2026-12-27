import numpy as np


def forecast(x):
    """Thin the weekly M3+ Poisson forecast using a beta-smoothed M4+ fraction."""
    # A Gutenberg-Richter b-value of one gives a Beta(1, 9) prior mean.
    fraction = (np.asarray(x["n4"], dtype=float) + 1.0) / (
        np.asarray(x["n3"], dtype=float) + 10.0
    )
    p3 = np.clip(np.asarray(x["climbed3"], dtype=float), 0.0, 1.0)
    if np.any(p3 == 1.0):
        p3 = np.minimum(p3, np.nextafter(1.0, 0.0))
    return -np.expm1(fraction * np.log1p(-p3))
