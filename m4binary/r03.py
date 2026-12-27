import numpy as np


def shift(x, p):
    """Raise weekly odds for a near-mainshock catalog peak absent from post-origin counts."""
    peak = x["cat_maxmag"].to_numpy(float)
    counts = x[["n4", "n5", "n6", "n7"]].to_numpy(float)
    excess = np.maximum(peak[:, None] - (np.arange(4, 8) - 0.05), 0.0)
    evidence = np.maximum(1.0 - counts, 0.0) ** 2 * (1.0 - np.exp(-(excess / 0.35) ** 2))
    gap = np.maximum(x["mag"].to_numpy(float) - peak, 0.0)
    return 1.5 * (1.0 - np.prod(1.0 - evidence, axis=1)) * np.exp(-(gap / 1.2) ** 2)
