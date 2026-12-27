import numpy as np
from scipy.special import softmax


def forecast(x):
    """Average weekly M4+ hazards over regional Gutenberg-Richter slopes."""
    b = np.array([0.7, 0.85, 1.0, 1.15, 1.3])
    prior = -0.5 * ((b - 1.0) / 0.18) ** 2
    q = 10.0 ** (-b)
    n3 = x["n3"].to_numpy(dtype=float)[:, None]
    n4 = x["n4"].to_numpy(dtype=float)[:, None]

    # Use the observed M4+ fraction only where M3+ counts are complete.
    loglike = n4 * np.log(q) + (n3 - n4) * np.log1p(-q)
    complete = x["mcat"].to_numpy()[:, None] <= 3.0
    weights = softmax(prior + np.where(complete, loglike, 0.0), axis=1)

    # Scale the reference weekly intensity relative to the usual b = 1.
    p = np.clip(x["climbed4"].to_numpy(dtype=float), 0.0, 1.0 - 1e-14)
    log_survival = np.log1p(-p)[:, None] * (q / 0.1)
    return np.clip(np.sum(weights * -np.expm1(log_survival), axis=1), 0.0, 1.0)
