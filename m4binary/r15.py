import numpy as np


def shift(x, p):
    """Raise weekly M4+ log odds for a productive catalog peak beyond the post-origin magnitude bin."""
    counts = x[["n3", "n4", "n5", "n6", "n7"]].fillna(0).to_numpy(dtype=float)
    extra = np.maximum(x["cat_count"].fillna(0).to_numpy(dtype=float) - counts[:, 0], 0)
    peak = x["cat_maxmag"].fillna(0).to_numpy(dtype=float)
    upper = np.where(counts > 0, np.arange(4, 9), 3).max(axis=1)
    excess = np.maximum(peak - upper + 0.1, 0)

    # Express cumulative magnitude counts in units of one M3 parent's productivity.
    productivity = 10.0 ** (0.8 * np.arange(5))
    background = 1.0 + counts @ np.diff(productivity, prepend=0.0)
    parent = 10.0 ** (0.8 * (np.clip(peak, 3, 10) - 3))
    return np.log(10.0) * 0.8 * excess * (extra / (1.0 + extra)) * (parent / (background + parent))
