import numpy as np


def forecast(x):
    """Attenuate learned cumulative hazard as depth exceeds the shallow seismic zone."""
    p = np.clip(np.nan_to_num(np.asarray(x["p0"], dtype=float)), 0.0, 1.0)
    depth = np.maximum(np.nan_to_num(np.asarray(x["depth"], dtype=float)), 0.0)
    # Retain half the hazard even at great depth given observed early activity.
    multiplier = 0.5 + 0.5 / (1.0 + (depth / 70.0) ** 2)
    return 1.0 - np.power(1.0 - p, multiplier)
