import numpy as np


def forecast(x):
    """Logarithmically pool the learned, ETAS and count weekly M4+ forecasts."""
    p = np.clip(x[["climbed4", "etas4", "v5294"]].to_numpy(dtype=float),
                1e-12, 1.0 - 1e-12)
    log_odds = (np.log(p) - np.log1p(-p)).mean(axis=1)
    return 1.0 / (1.0 + np.exp(-log_odds))
