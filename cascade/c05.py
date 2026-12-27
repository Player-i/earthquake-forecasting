"""Offset calibration for the first unseen magnitude band and the next step."""

import numpy as np
from scipy.special import expit, logit


def _ladder(frame):
    # The seed and its observed offspring both count toward the current record.
    seed = np.asarray(frame["mag"], dtype=float)
    peak = np.asarray(frame["maxmag"], dtype=float)
    record = np.fmax(seed, peak)
    upper = record >= 3.95
    gap = np.where(upper, 4.95, 3.95) - record
    near = np.clip(1.0 - 2.0 * gap, -1.0, 1.0)
    overtook = np.clip((peak - seed) / 0.5, -1.0, 1.0)
    p4, p5, p6 = (np.asarray(frame[k], dtype=float)
                  for k in ("base4", "base5", "base6"))
    first = np.where(upper, p5, p4)
    following = np.where(upper, p6, p5)
    ratio = following / np.maximum(first, 1e-12)
    return upper, near, overtook, first, ratio


def _calibrate(train, test, hit, continuation):
    # Prior standard deviations of the log-odds adjustments. Allow a small
    # departure from the common calibration for the higher starting band.
    scale = np.array([0.15, 0.12, 0.15, 0.10, 0.08])
    if continuation:
        scale *= 0.8

    def offset(rows):
        p = rows[4 if continuation else 3]
        return logit(np.clip(p, 1e-12, 1 - 1e-12))

    z = offset(train)
    p = expit(z)
    info = p * (1 - p)
    center = np.sum(info * z) / max(np.sum(info), 1e-12)

    def design(rows, logits):
        upper, near, overtook = rows[:3]
        relative = np.clip((logits - center) / 2, -1.5, 1.5)
        features = np.column_stack((np.ones_like(logits), upper, near,
                                    overtook, relative))
        return np.nan_to_num(features) * scale

    x = design(train, z)
    coef = np.zeros(x.shape[1])
    # Ridge logistic regression with a fixed baseline offset. Empty risk
    # sets leave the offset untouched, including in all-negative folds.
    for _ in range(6):
        prob = expit(z + np.einsum("ij,j->i", x, coef))
        score = np.einsum("ij,i->j", x, hit - prob) - coef
        hess = np.eye(len(coef)) + np.einsum(
            "ij,ik,i->jk", x, x, prob * (1 - prob))
        step = np.linalg.solve(hess, score)
        coef += step
        if np.max(np.abs(step)) < 1e-7:
            break

    zt = offset(test)
    delta = np.einsum("ij,j->i", design(test, zt), coef)
    return expit(zt + np.clip(delta, -0.4, 0.4))


def predict(train, y, test):
    """Forecast a weekly M5 crossing, pooling equal steps in magnitude."""
    tr, te = _ladder(train), _ladder(test)
    y4, y5, y6 = np.asarray(y, dtype=float).T
    first_hit = np.where(tr[0], y5, y4)
    next_hit = np.where(tr[0], y6, y5)
    first = _calibrate(tr, te, first_hit, continuation=False)

    # Exceedances in the forecast week are nested, regardless of event
    # order. A direct jump to M5 also qualifies as an M4 exceedance.
    at_risk = first_hit > 0
    subset = tuple(a[at_risk] for a in tr)
    step = _calibrate(subset, te, next_hit[at_risk], continuation=True)
    # For a sequence already at M4 the first new band is M5 itself.
    return np.clip(np.where(te[0], first, first * step), 1e-12, 1 - 1e-12)
