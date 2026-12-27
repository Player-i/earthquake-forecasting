import numpy as np


def forecast(x):
    """Scale weekly M4+ hazard for lower aftershock productivity at depth."""
    depth = np.maximum(np.asarray(x["depth"], dtype=float), 0.0)
    p = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0 - 1e-15)
    # A shallow crustal contribution decays over 35 km, neutral at 15 km.
    productivity = 0.65 + 0.35 * np.exp((15.0 - depth) / 35.0)
    return -np.expm1(productivity * np.log1p(-p))
