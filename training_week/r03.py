import numpy as np
from scipy.special import expit, logit


def forecast(x):
    """Temper learned ETAS log odds toward a magnitude-dependent productivity prior."""
    p0 = np.clip(np.asarray(x["p0"], dtype=float), 1e-8, 1 - 1e-8)
    mag = np.asarray(x["mag"], dtype=float)
    # For active sequences, start at 0.1 expected weekly events at M5.
    rate = 0.1 * 10 ** (0.6 * (mag - 5.0))
    prior = np.clip(-np.expm1(-rate), 1e-8, 1 - 1e-8)
    return expit(0.9 * logit(p0) + 0.1 * logit(prior))
