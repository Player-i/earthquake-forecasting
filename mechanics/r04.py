"""Partial pooling of residual M4+ risk, as in hospital risk adjustment.

The frozen forecast may miss differences in aftershock productivity between
faulting styles, and these differences may change once larger events appear.
Each style-by-activity cell borrows strength from both margins. Sparse cells
shrink toward the additive fit, and uncertain mechanisms toward the population
mix. A common empirical Bayes variance controls the size of the corrections.
"""

import numpy as np
from scipy.special import expit, logit


def _groups(frame):
    mix = frame[["fm_thrust", "fm_normal", "fm_strike"]].to_numpy(float)
    trust = (frame["fm_ok"].to_numpy(float)
             * (0.5 + 0.5 * frame["fm_coherence"].to_numpy(float))
             / (1.0 + frame["fm_dist"].to_numpy(float) / 300.0))

    # No M3+, only M3s, one M4+, or repeated M4+.
    n3 = frame["n3"].to_numpy()
    n4 = frame["n4"].to_numpy()
    stage = (n3 > 0).astype(int) + (n4 > 0) + (n4 > 1)
    return mix, trust, np.eye(4)[stage]


def predict(train, y, test):
    p = train["p"].to_numpy(float)
    info = p * (1.0 - p)
    mix, trust, activity = _groups(train)
    weights = info * trust
    reference = (np.average(mix, axis=0, weights=weights)
                 if weights.sum() else np.full(3, 1.0 / 3.0))
    frequency = np.average(activity, axis=0, weights=info)

    def design(m, reliability, a):
        style = reliability[:, None] * (m - reference)
        cell = (style[:, :, None] * a[:, None, :]).reshape(len(m), 12)
        # Gaussian random effect scales in log-odds units.
        return np.column_stack((0.22 * style, 0.12 * (a - frequency),
                                0.18 * cell))

    x = design(mix, trust, activity)
    # Under a local logistic approximation, E[score' score] is
    # tr(F) + variance * tr(F^2). Stabilize this moment toward variance 1.
    score = x.T @ (y - p)
    fisher = x.T @ (info[:, None] * x)
    variance = np.clip((score @ score - np.trace(fisher) + 8.0)
                       / (np.sum(fisher ** 2) + 8.0), 0.2, 2.0)

    offset = logit(p)
    precision = np.eye(x.shape[1]) / variance
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        mu = expit(offset + x @ beta)
        grad = x.T @ (y - mu) - precision @ beta
        curvature = x.T @ ((mu * (1.0 - mu))[:, None] * x) + precision
        step = np.linalg.solve(curvature, grad)
        beta += step / max(1.0, np.max(np.abs(x @ step)))
        if np.max(np.abs(step)) < 1e-9:
            break

    return expit(logit(test["p"].to_numpy(float)) + design(*_groups(test)) @ beta)
