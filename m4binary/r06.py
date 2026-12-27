import numpy as np


def shift(x, p):
    """Taper weekly M4+ odds outside the productive mid-crustal depth range."""
    depth = x["depth"].to_numpy(dtype=float, na_value=np.nan)
    z = np.maximum(depth, 0.0)
    # Keep the near-surface penalty modest given uncertain or fixed depths.
    shallow = 0.24 * np.exp(-0.5 * (z / 4.5) ** 2)
    intermediate = 0.75 / (1.0 + np.exp((42.0 - z) / 9.0))
    deep = 0.65 / (1.0 + np.exp((105.0 - z) / 25.0))
    return np.where(np.isfinite(depth), -shallow - intermediate - deep, 0.0)
