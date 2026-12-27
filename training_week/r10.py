import numpy as np
from scipy.special import expit


def forecast(x):
    """Mix short-lived and persistent hazards using magnitude-scaled count evidence."""
    p = np.clip(np.asarray(x.p0, float), 0., 1.)
    # Estimate M4-equivalent activity, discounting incomplete M3 observations.
    count = 0.5 * (np.asarray(x.n4, float) + 0.1 * np.asarray(x.n3, float))
    # Geometric count likelihoods allow broad productivity scatter within regimes.
    typical = 10. ** (0.8 * (np.asarray(x.mag, float) - 6.))
    short, long = 0.5 * typical, 2. * typical
    log_bf = np.log1p(short) - np.log1p(long)
    log_bf += count * (np.log1p(1. / short) - np.log1p(1. / long))
    persistent = expit(log_bf)
    # Equal prior weights center the two hazard multipliers on the learned rate.
    survival = 1. - p
    return 1. - ((1. - persistent) * survival ** 0.7 + persistent * survival ** 1.3)
