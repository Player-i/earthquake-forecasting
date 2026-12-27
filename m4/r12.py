"""Mix Gamma productivity and Omori decay rates to temper sparse M3-only risk."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    n, age, start = x[["n3", "age", "start"]].to_numpy(float).T

    # Two equally likely Omori exponents, 1 +/- 0.2 for one observed event.
    # Normalize their future/past exposure ratios to preserve mean hazard.
    d = np.array([-0.2, 0.2])[:, None] / np.sqrt(n)
    past = (age + 0.01)**d - 0.01**d
    future = (start + 7.01)**d - (start + 0.01)**d
    ratio = future / past
    scale = ratio / ratio.mean(axis=0)

    # Shared Gamma multiplier with posterior shape n + 1/2. Condition
    # the mixture on no M4+ before restoring the supplied M4+ marginal.
    shape = n + 0.5
    with np.errstate(divide="ignore"):
        hazard = -np.log1p(-small)
    large = -np.log1p(-np.minimum(big, 1 - 1e-15))
    rate = shape / scale
    quiet = np.exp(-shape * np.log1p(large / rate))
    risk = -np.expm1(-shape * np.log1p(hazard / (rate + large)))
    return combine((quiet * risk).sum(axis=0) / quiet.sum(axis=0), big)
