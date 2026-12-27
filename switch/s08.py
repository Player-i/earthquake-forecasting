"""A pooled, regularized scorecard for residual risk in the supplied prior."""

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def _factors(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    n = col("n3")
    clock = np.tanh((col("zClock") + 0.5 * (col("scanUp") - col("scanDown"))) / 3)
    fresh = np.tanh((1 - col("lastClockGap")) / 1.3)
    surge = np.tanh(np.maximum(col("switchBF"), 0) / 2)

    # Count how broadly activity persists through day two, allowing for the
    # number of chances to populate its bins under an Omori clock.
    edges = np.arange(4, 9) / 4
    masses = np.diff(np.log1p(edges / 0.03)) / np.log1p(2 / 0.03)
    expected = -np.expm1(n[:, None] * np.log1p(-masses))
    occupied = sum((col("tBin" + str(j)) > 0).astype(float) for j in range(4, 8))
    spread = np.sqrt(0.6 + (expected * (1 - expected)).sum(axis=1))
    breadth = np.tanh((occupied - expected.sum(axis=1)) / (1.5 * spread))

    # Separate growth in event size from growth in the number of events.
    day_one = col("d1")
    count_change = np.log1p(n - day_one) - np.log1p(day_one)
    severity = np.tanh(0.55 * (col("splitEnergy") - count_change)
                       + col("trendM") * n / (n + 3))
    following = col("follow")
    renewal = (col("daughter") + col("branch")
               + col("recenter") * following / (following + 2)) / 3
    slope = np.tanh(2 * (1 - col("localSlope")))
    outside = np.tanh(np.log1p(col("shellLate"))
                      - 0.4 * np.log1p(col("shellEarly"))
                      - 0.6 * np.log1p(col("shellPrior") / 730))

    # Interactions give a change in one risk factor different weight when
    # another source of evidence supports it. All factors are bounded.
    return np.column_stack((
        clock, fresh, breadth, severity, renewal, slope, outside,
        surge * fresh, breadth * severity, renewal * slope,
        np.maximum(clock, 0) * outside,
    ))


def _prior(frame):
    return np.clip(np.column_stack([np.asarray(frame["r" + str(k)], dtype=float)
                                    for k in (4, 5, 6)]), 1e-10, 1 - 1e-10)


def predict(train, y, test):
    prior = _prior(test)
    if not len(train) or not len(test):
        return np.minimum.accumulate(prior, axis=1)

    x = _factors(train)
    seen = np.maximum(np.asarray(train["mag"]), np.asarray(train["maxmag"]))
    net = np.unique(np.asarray(train["net"]), return_inverse=True)[1].ravel()
    y = np.asarray(y)
    # One Fisher scoring step at the prior. Ridge precision is higher for
    # interactions and keeps even a fold with no events well conditioned.
    info = np.diag([64.0] * 7 + [160.0] * 4)
    score = np.zeros(x.shape[1])
    exposure = np.zeros(len(train))
    for cutoff, p in zip((3.95, 4.95, 5.95), _prior(train).T):
        crossing = seen < cutoff
        weight = np.where(crossing, 1.0, 0.25)
        w = weight * p * (1 - p)
        exposure += w

        # Remove nuisance intercepts for network and crossing status at
        # each threshold. No region codes or regional estimates at inference.
        group = 2 * net + crossing
        mass = np.bincount(group, weights=w)
        totals = np.column_stack([np.bincount(group, weights=w * z) for z in x.T])
        centered = x - totals[group] / mass[group, None]
        score += np.einsum("ij,i->j", centered, weight * ((y >= cutoff) - p))
        info += np.einsum("ij,ik->jk", centered * w[:, None], centered)

    beta = solve(info, score, assume_a="pos")
    center = np.average(x, axis=0, weights=exposure)
    change = np.einsum("ij,j->i", _factors(test) - center, beta)
    # A common shift preserves the ordering of the three exceedance risks.
    shift = 0.22 * np.tanh(0.6 * change / 0.22)
    return np.minimum.accumulate(expit(logit(prior) + shift[:, None]), axis=1)
