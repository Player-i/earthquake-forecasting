import numpy as np
from scipy.special import softmax


def forecast(x):
    """Update baseline hazard with Bayesian M3 reporting completeness under Gutenberg–Richter scaling."""
    p = np.clip(np.asarray(x["p0"], dtype=float), 0.0, 1.0)
    n = np.asarray(x["n3"], dtype=float)[:, None]
    k = np.asarray(x["n4"], dtype=float)[:, None]

    # With b=1 and complete M4 reporting, each M4+ corresponds to nine
    # M3–4 events, of which a fraction q is observed. Use a Beta(2,1) prior.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    q = (nodes + 1.0) / 2.0
    ratio = 9.0 * q
    log_like = (n - k) * np.log(ratio) - n * np.log1p(ratio)
    posterior = softmax(log_like + np.log(weights * q), axis=1)

    # Average the count-to-hazard conversion over detection uncertainty.
    # Center on the prior and give equal weight to unchanged baseline hazard
    # because true magnitude variation can also change the observed fraction.
    conversion = 1.0 / (1.0 + ratio)
    relative = (posterior @ conversion) / np.dot(weights * q, conversion)
    return 1.0 - np.power(1.0 - p, (1.0 + relative) / 2.0)
