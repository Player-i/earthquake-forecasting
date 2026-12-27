"""Partial pooling of crossing rate and conditional tail calibrations."""

import numpy as np
from scipy.special import expit, logit


def _prior(frame):
    p4 = np.clip(np.asarray(frame["base4"], float), 1e-10, 1 - 1e-10)
    p5 = np.clip(np.asarray(frame["base5"], float), 1e-12, p4 * (1 - 1e-10))
    return p4, p5


def _features(frame, p4, p5):
    # Compare the forecast's implied magnitude slope with the historical
    # slope. Rate ratios avoid a spurious discrepancy when M4 saturates.
    implied = np.log10(np.log1p(-p4) / np.log1p(-p5))
    historical = (np.asarray(frame["locTailB"]) + np.asarray(frame["areaTailB"])) / 2
    capture = (np.asarray(frame["locCapture"]) + np.asarray(frame["areaCapture"])) / 2
    return np.column_stack((logit(p4), capture, implied - historical))


def _fit(prob, target, x, region, prior_sd, region_sd):
    """Penalized logistic regression with one nuisance offset per network."""
    beta = np.zeros(x.shape[1])
    if not len(target):
        return beta
    offset = logit(prob)
    shifts = np.zeros(region.max() + 1)
    precision = np.diag(np.asarray(prior_sd) ** -2)
    group_precision = region_sd ** -2

    def totals(values):
        return np.bincount(region, weights=values, minlength=len(shifts))

    for _ in range(8):
        p = expit(offset + np.einsum("ij,j->i", x, beta) + shifts[region])
        residual = target - p
        weight = p * (1 - p)
        # Eliminate the diagonal block of network parameters before solving
        # the small shared system. Sparse networks shrink toward zero.
        hx = np.einsum("ni,nj,n->ij", x, x, weight) + precision
        hg = totals(weight) + group_precision
        cross = np.column_stack([totals(weight * col) for col in x.T])
        gx = np.einsum("ni,n->i", x, residual) - precision @ beta
        gg = totals(residual) - group_precision * shifts
        scaled = cross / hg[:, None]
        step = np.linalg.solve(hx - scaled.T @ cross, gx - scaled.T @ gg)
        local = (gg - cross @ step) / hg
        # Limit large jumps when an offset starts at very low odds.
        size = max(np.max(np.abs(local)), np.max(np.abs(step)))
        beta += step / max(1., size)
        shifts += local / max(1., size)
        if size < 1e-6:
            break
    return beta


def predict(train, y, test):
    """Transfer only the common corrections to a previously unseen region."""
    p4, p5 = _prior(train)
    q4, q5 = _prior(test)
    if len(train) == 0:
        return q5
    a = _features(train, p4, p5)
    b = _features(test, q4, q5)
    # Scale in fixed physical units, bounding extrapolation under shift.
    center = np.ma.median(np.ma.masked_invalid(a), axis=0).filled(0.)
    units = np.array([1.5, .20, .20])

    def design(values):
        z = np.nan_to_num((values - center) / units, nan=0.)
        return np.column_stack((np.ones(len(values)), np.clip(z, -2., 2.)))

    x, z = design(a), design(b)
    _, network = np.unique(np.asarray(train["net"]), return_inverse=True)
    hit = y[:, 0] > 0
    # Factor the nested likelihood. M4 observations inform the common
    # crossing probability without acting as extra M5 tail observations.
    rate = _fit(p4, y[:, 0], x[:, :3], network, [.09, .07, .07], .25)
    tail = _fit(p5[hit] / p4[hit], y[hit, 1], x[hit], network[hit],
                [.16, .09, .10, .15], .40)
    correction = np.clip(z[:, :3] @ rate, -.35, .35)
    tail_correction = np.clip(z @ tail, -.45, .45)
    result = expit(logit(q4) + correction) * expit(logit(q5 / q4) + tail_correction)
    return np.clip(result, 1e-12, 1 - 1e-12)
