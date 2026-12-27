import numpy as np


def forecast(x):
    """Shrink the count model's weekly hazard toward ETAS for sparse sequences."""
    # Ten M3+ events imply roughly one M4+ event under Gutenberg–Richter.
    n = np.maximum(x["n3"].to_numpy(dtype=float), 1.0)
    weight = n / (n + 10.0)
    etas = np.clip(x["climbed4"].to_numpy(dtype=float), 0.0, 1.0 - 1e-12)
    count = np.clip(x["v5294"].to_numpy(dtype=float), 0.0, 1.0 - 1e-12)
    log_survival = (1.0 - weight) * np.log1p(-etas) + weight * np.log1p(-count)
    return -np.expm1(log_survival)
