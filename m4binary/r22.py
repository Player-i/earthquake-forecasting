import numpy as np


def shift(x, p):
    """Add a weekly M4+ trigger hazard for M3 swarms peaking just below M4."""
    count = x["n3"].to_numpy(dtype=float)
    peak = x["cat_maxmag"].to_numpy(dtype=float)
    active = (x["n4"].to_numpy() == 0) & (count > 1) & (peak >= 3) & (peak < 4)
    # Discount each additional M3 trigger by its peak's magnitude gap to M4.
    hazard = np.where(active, 0.1 * (count - 1) * 10.0 ** (peak - 4), 0.0)
    # Independent extra hazard changes survival from (1-p) to (1-p) exp(-hazard).
    return np.log1p(np.expm1(np.minimum(hazard, 3.0)) / np.clip(np.asarray(p), 1e-9, 1.0))
