import numpy as np


def shift(x, p):
    """Estimate hidden M4+ activity from a thinned Gutenberg–Richter cascade."""
    mag = x["mag"].to_numpy(dtype=float, na_value=np.nan)
    mc = x["mcat"].to_numpy(dtype=float, na_value=np.nan)
    n4 = x["n4"].to_numpy(dtype=float, na_value=np.nan)
    count = x["cat_count"].to_numpy(dtype=float, na_value=np.nan)

    # A b=1 tail gives the visible fraction above the completeness threshold.
    gap = np.logaddexp(0.0, 10.0 * (mc - 4.0)) / 10.0
    visible = 10.0 ** (-gap)
    # Exponential prior on cascade size, centered on one M4+ follower
    # for a magnitude 5.2 mainshock. Exclude the mainshock from the update.
    productivity = 10.0 ** (0.85 * (np.clip(mag, 0.0, 10.0) - 5.2))
    followers = np.maximum(n4 - 1.0, 0.0)
    hidden = (1.0 - visible) * (1.0 + followers) / (visible + 1.0 / productivity)
    sparse = 1.0 / np.sqrt(1.0 + np.maximum(count - 1.0, 0.0))
    delta = sparse * np.log1p(hidden / (1.0 + followers))
    return np.where((count > 0) & np.isfinite(delta), delta, 0.0)
