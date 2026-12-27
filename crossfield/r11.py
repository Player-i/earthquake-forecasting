"""Shrink recent M4+ scoring form toward the training sequences' decay rate."""

import numpy as np
from scipy.special import expit, logit


def _counts(x):
    age = np.asarray(x["age"], dtype=float)
    first = np.asarray(x["d1_4"], dtype=float)
    late = np.asarray(x["n4"], dtype=float) - first
    valid = ((np.asarray(x["has_day1"]) == 1) & np.isfinite(age) & (age > 1)
             & np.isfinite(first) & np.isfinite(late) & (first >= 0) & (late >= 0))
    # Integrated 1/(t + 0.05) exposure after day one relative to day one.
    exposure = np.log1p((np.where(valid, age, 1.) - 1.) / 1.05) / np.log(21.)
    return np.where(valid, first, 0.), np.where(valid, late, 0.), exposure


def predict(train, y, test):
    """Adjust incumbent odds for partially pooled day-two M4+ scoring surprise."""
    first, late, exposure = _counts(train)
    # Estimate the league-wide late/early rate ratio with an Omori prior.
    ratio = (late.sum() + 8.) / (first @ exposure + 8.)

    def features(x):
        a, b, e = _counts(x)
        odds = ratio * e
        share = odds / (1. + odds)
        # Beta posterior mean minus league share, with eight prior events.
        surprise = (b - share * (a + b)) / (a + b + 8.)
        p = np.nan_to_num(np.asarray(x["p"], dtype=float), nan=0.5)
        return logit(np.clip(p, 1e-6, 1 - 1e-6)), surprise

    offset, z = features(train)
    # One offset-logistic coefficient, N(0, 0.5^2) prior. The penalized
    # score is strictly decreasing and its root lies in +/- sum(|z|)/4.
    bound = np.abs(z).sum() / 4.
    lo, hi = -bound, bound
    for _ in range(55):
        beta = (lo + hi) / 2.
        if z @ (y - expit(offset + beta * z)) > 4. * beta:
            lo = beta
        else:
            hi = beta
    offset, z = features(test)
    return np.clip(expit(offset + beta * z), 1e-6, 1 - 1e-6)
