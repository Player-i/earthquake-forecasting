"""A pooled renewal-rate correction to the incumbent weekly probabilities."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize


def _signals(x):
    def field(name):
        return x[name].to_numpy(dtype=float)

    n = field("n3")
    early = field("d1")
    late = n - early
    final = field("last6")

    # Estimate how much apparent growth could be recovery of small reports.
    capture = (field("locCapture") + field("areaCapture")) / 2
    drift = (field("locDrift") + field("areaDrift")) / 2
    coverage = np.clip((capture + drift - 0.30) / 0.40, 0, 1)
    recovery = np.minimum(0, field("shiftLow")) * np.sqrt(
        early * late / ((early + 3) * (late + 3))
    )

    # Gamma-smoothed incidence ratios in successive Omori clock intervals.
    # Allow a persistent background component in each denominator.
    bg = np.minimum(field("core730") / 730, 3)
    day_ratio = np.log((late + 1.5) / (0.19 * early + 0.81 * bg + 1.5))
    end_ratio = np.log((final + 0.8) / (0.24 * (late - final) + 0.07 * bg + 0.8))
    renewal = np.tanh(0.8 * day_ratio + 0.6 * end_ratio + 1.5 * recovery)

    # A new generation should leave descendants and maintain activity.
    chain = np.sqrt(field("branch") * field("daughter"))
    fresh = np.exp(-np.minimum(field("lastClockGap"), 20))
    quiet = (1 - fresh) / np.sqrt(1 + late)
    large = (field("n35") - (1 - capture) * n) / (n + 5)
    signals = np.column_stack([
        0.15 * renewal,
        0.18 * renewal * chain,
        0.12 * (chain - 0.4) * fresh,
        0.12 * np.tanh(field("splitEnergy") / 2) * fresh,
        0.10 * quiet,
        0.16 * quiet * (coverage - 0.7),
        0.18 * recovery,
        0.12 * np.tanh(4 * drift),
        0.14 * np.tanh(4 * large),
        0.10 * np.tanh((1 - field("locTailB")) * 3),
    ])
    peak = np.maximum(field("mag"), field("maxmag"))
    r = np.clip(x[["r4", "r5", "r6"]].to_numpy(dtype=float), 1e-9, 1 - 1e-9)
    return signals, peak, logit(r)


def _design(signals, peak, offset, k):
    # Most of the update is shared. Allow a smaller deviation for crossings
    # and for the magnitude tail, plus mild recalibration of the prior.
    crossing = (peak < k - 0.05).astype(float)
    tail = float(k >= 5)
    return np.column_stack([
        signals, 0.6 * crossing[:, None] * signals, 0.5 * tail * signals,
        0.07 * np.ones(len(peak)), 0.08 * crossing, 0.08 * tail * crossing,
        0.06 * np.tanh((offset[:, k - 4] + 2 * (k - 3)) / 2),
    ])


def predict(train, y, test):
    # The feature scales are prior standard deviations on log odds.
    levels = np.arange(4, 7)
    training = _signals(train)
    design = np.vstack([_design(*training, k) for k in levels])
    offset = training[2].T.ravel()
    observed = (np.asarray(y)[None, :] >= levels[:, None] - 0.05).ravel()

    def objective(beta):
        z = offset + np.einsum("ij,j->i", design, beta)
        loss = (np.logaddexp(0, z) - observed * z).sum()
        grad = np.einsum("ij,i->j", design, expit(z) - observed)
        return loss + 0.5 * np.sum(beta**2), grad + beta

    beta = minimize(objective, np.zeros(design.shape[1]), jac=True,
                    method="L-BFGS-B", options={"maxiter": 30}).x

    future = _signals(test)
    update = np.column_stack([
        np.einsum("ij,j->i", _design(*future, k), beta) for k in levels
    ])
    # Soften large corrections, especially reductions in quiet cases.
    bound = np.where(update < 0, 0.28, 0.52)
    result = expit(future[2] + bound * np.tanh(update / bound))
    return np.minimum.accumulate(result, axis=1)
