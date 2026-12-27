"""Calibrate Omori probabilities jointly with Båth-law and crossing features.

Treat 1.15 as a soft reference gap between a mainshock and its largest
aftershock. Size surprises can indicate a second productive event, while
the gap from that reference to each target describes how far into the
tail we need to extrapolate. Fit all three marginal log losses together.
The supplied log odds are offsets, and feature multipliers are prior
coefficient scales for ridge regularization. No class balancing is used.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame, full):
    def col(name):
        return np.nan_to_num(np.asarray(frame[name], dtype=float), nan=0.0)

    m, depth, radius, age, start = map(col, ("mag", "depth", "radius", "age", "start"))
    n3, n4, n5, n6, n7 = [col("n" + str(k)) for k in range(3, 8)]
    l3, l4, l5 = np.log1p(n3), np.log1p(n4), np.log1p(n5)
    # Missing sub-M4 events can reflect catalog completeness or a short sample.
    fraction = (n4 + 0.5) / (n3 + 2.0)
    small = np.log1p(n3 - n4)
    depth_term = np.log1p(depth.clip(min=0) / 15) - 0.8
    delay = np.log1p(np.maximum(start - age, 0) / (age + 0.2))
    # Coarsen the maximum to its observed bin in the issued arm.
    largest = 3.3 + sum((v > 0).astype(float) for v in (n4, n5, n6, n7))
    if full:
        largest = col("maxmag")
    surprise = np.clip(largest - m + 1.15, -3, 4)
    promotion = np.maximum(largest - m, 0)
    effective = np.maximum(m, largest)
    base = [
        1.25 * np.ones_like(m), 0.45 * (m - 5.8),
        0.32 * depth_term, 0.24 * (depth > 65),
        0.25 * np.log(np.maximum(radius, 1) / 80),
        0.44 * np.log((age + 0.2) / 2.2), 0.62 * delay,
        0.45 * (l3 - 1), 0.52 * l4, 0.24 * l5, 0.15 * np.log1p(n6),
        0.27 * (n4 > 0), 0.27 * small, 0.36 * (n3 == n4),
        0.8 * (fraction - 0.35), 0.20 * np.maximum(l3 - 2, 0),
        0.24 * surprise, 0.28 * np.maximum(surprise, 0),
        0.50 * promotion, 0.22 * (largest >= m),
    ]
    if full:
        # Recent intensity and elapsed quiet time separate ongoing swarms
        # from rapid decay, even at equal cumulative counts.
        recent = np.log1p(col("recent"))
        quiet = np.log1p(8 * np.maximum(age - col("last"), 0))
        late = np.log1p(np.maximum(n3 - col("d1"), 0))
        late4 = np.log1p(np.maximum(n4 - col("d1_4"), 0))
        base.extend([
            0.54 * recent, 0.31 * np.log1p(col("last6")),
            0.32 * (quiet - 1.6), 0.44 * late, 0.36 * late4,
            0.33 * (col("avgmag") - 4),
            0.26 * (np.log1p(col("energy")) - l3),
            0.86 * (col("radial") - 0.5), 0.47 * (col("outer") - 0.5),
        ])

    blocks, offsets = [], []
    for k, count in zip((4, 5, 6), (n4, n5, n6)):
        prior = np.clip(col("p" + str(k)), 1e-8, 1 - 1e-8)
        offset = np.clip(np.log(prior) - np.log1p(-prior), -16, 7)
        offsets.append(offset)
        t = k - 4
        gap = effective - 1.15 - k
        crossed = (count > 0).astype(float)
        # A common change per magnitude plus small departures from it.
        # Saturating hinges let the fit distinguish targets above the seed.
        extra = [
            np.full_like(m, 0.44 * t), np.full_like(m, 0.22 * (k == 5)),
            0.19 * (offset + 2 + 2.3 * t), 0.25 * np.maximum(offset, 0),
            0.30 * np.clip(gap, -1, 1), 0.28 * np.maximum(-gap - 1.15, 0),
            0.22 * np.clip(largest - k, -1, 1), 0.26 * crossed,
            0.20 * np.log1p(count), 0.13 * gap.clip(-2, 2) * crossed,
            0.13 * t * (m - 5.8), 0.10 * t * depth_term,
            0.13 * t * (l3 - 1), 0.12 * t * l4,
            0.46 * t * (fraction - 0.35), 0.13 * t * surprise,
        ]
        blocks.append(np.column_stack(base + extra))
    return np.concatenate(blocks), np.concatenate(offsets)


def predict(train, y, test):
    """Return nested M4+, M5+, M6+ probabilities in input row order."""
    full = "recent" in train
    x, initial = _design(train, full)
    target = np.asarray(y, dtype=float).T.reshape(-1)
    # Precondition the penalized likelihood using its initial diagonal.
    p = expit(initial)
    scale = 1 / np.sqrt(1 + np.einsum("ij,i,ij->j", x, p * (1 - p), x))
    x *= scale

    def loss(w):
        logits = initial + np.einsum("ij,j->i", x, w)
        error = expit(logits) - target
        penalty = w * scale**2
        value = (np.logaddexp(0, logits) - target * logits).sum()
        grad = np.einsum("ij,i->j", x, error) + penalty
        return value + 0.5 * (w * penalty).sum(), grad

    fit = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                   options={"maxiter": 90, "ftol": 1e-10})
    xt, prior = _design(test, full)
    raw = expit(prior + np.einsum("ij,j->i", xt, fit.x * scale)).reshape(3, -1)

    # Three-point decreasing isotonic projection pools any crossing forecasts.
    a, b, c = raw
    pooled = (a + b + c) / 3
    a = np.maximum(np.maximum(a, (a + b) / 2), pooled)
    c = np.minimum(np.minimum(c, (b + c) / 2), pooled)
    return np.clip(np.column_stack((a, np.clip(b, c, a), c)), 1e-9, 1 - 1e-9)
