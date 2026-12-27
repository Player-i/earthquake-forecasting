import numpy as np
from scipy.special import hyp1f1


def forecast(x):
    """Update Gutenberg-Richter M4+ mark probabilities by beta-binomial thinning."""
    # A b-value of one gives a 10% M4+ share among M3+ events.
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)
    alpha = 2.0 + n4
    total = 20.0 + n3

    # Infer the M3+ Poisson rate from the baseline M4+ weekly probability.
    p = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0 - 1e-15)
    rate = -np.log1p(-p) / 0.1
    # Average exp(-rate * mark) over the posterior Beta distribution.
    with np.errstate(all="ignore"):
        zero = hyp1f1(alpha, total, -rate)
    return np.where(np.isfinite(zero), np.clip(1.0 - zero, 0.0, 1.0), p)
