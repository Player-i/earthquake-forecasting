import numpy as np


def forecast(x):
    """Mix the learned Poisson rate with unit-mean gamma frailty for count overdispersion."""
    p = np.clip(np.asarray(x["p0"], dtype=float), 0.0, 1.0)
    # A 50% coefficient of variation allows for residual productivity variation.
    shape = 4.0
    with np.errstate(divide="ignore"):
        rate = -np.log1p(-p)
    return -np.expm1(-shape * np.log1p(rate / shape))
