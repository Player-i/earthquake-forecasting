import numpy as np


def shift(x, p):
    """Adjust weekly M4+ log odds for excess or scarce small-event reports."""
    total = x["cat_count"].to_numpy(dtype=float)
    n3 = x["n3"].to_numpy(dtype=float)
    mc = x["mcat"].to_numpy(dtype=float)

    # Allow for the usual increase in reported counts below M3.
    ratio = 1.6 * 10.0 ** np.clip(3.0 - mc, 0.0, 3.0)
    # Three pseudo-events at the reference ratio damp noisy short catalogs.
    residual = np.log((total / ratio + 3.0) / (n3 + 3.0))
    weight = np.clip((mc - 2.5) / 1.5, 0.0, 1.0)
    return np.nan_to_num(0.6 * weight * np.clip(residual, -2.0, 2.0))
