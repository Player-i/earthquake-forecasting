import numpy as np


def forecast(x):
    """Soften learned weekly M4+ aftershock log odds with a temperature of 1.05."""
    p = np.clip(x["climbed4"].to_numpy(dtype=float), 1e-12, 1 - 1e-12)
    log_odds = np.log(p) - np.log1p(-p)
    return 1 / (1 + np.exp(-log_odds / 1.05))
