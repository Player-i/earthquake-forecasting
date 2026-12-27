import numpy as np


def forecast(x):
    """Blend triggered decay with a stationary regional M4+ background."""
    age = np.clip(np.asarray(x.age, dtype=float), 0.0, 1e6)
    radius = np.clip(np.asarray(x.radius, dtype=float), 0.0, 1000.0)
    n3 = np.clip(np.asarray(x.n3, dtype=float), 1.0, 1e12)
    p = np.clip(np.asarray(x.climbed4, dtype=float), 0.0, 1.0 - 1e-12)

    # Assume two background M4+ events per year in a 50 km disk.
    daily4 = (2.0 / 365.25) * (radius / 50.0) ** 2
    # With b = 1, ten times as many background events enter n3.
    background3 = 10.0 * daily4 * age
    fraction = background3 / (n3 + background3)
    # Retain the learned forecast for the triggered share of the catalog.
    hazard = (1.0 - fraction) * (-np.log1p(-p)) + 7.0 * daily4
    return np.clip(-np.expm1(-hazard), 1e-12, 1.0 - 1e-12)
