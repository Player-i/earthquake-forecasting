import numpy as np


def shift(x, p):
    """Favor M5+ clusters whose remaining M3+ events skew toward small marks."""
    peak = x["cat_maxmag"].to_numpy(dtype=float)
    n3 = x["n3"].to_numpy(dtype=float)
    n4 = x["n4"].to_numpy(dtype=float)

    # Condition on the peak once. M5+ events are already included in n4.
    large = np.maximum(n4 - (peak >= 4), 0.0)
    small = np.maximum(n3 - n4 - ((peak >= 3) & (peak < 4)), 0.0)

    # Beta-binomial log Bayes factor for the M4+ fraction among M3+ marks.
    # Beta(1, 19) vs Beta(2, 18) gives prior means of 5% vs 10%.
    log_bf = np.log1p(small / 18.0) - np.log1p(large)
    weight = 0.5 * (1.0 + np.tanh((peak - 5.0) / 0.4))
    return np.nan_to_num(weight * log_bf, nan=0.0)
