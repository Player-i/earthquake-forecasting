"""Infer imperfect small-event detection from the observed magnitude mix."""

import numpy as np
from scipy.special import expit, logit, softmax
from scipy.optimize import minimize


def _features(x):
    p = np.nan_to_num(np.asarray(x["p"], float), nan=0.5)
    offset = logit(np.clip(p, 1e-6, 1 - 1e-6))
    total = np.maximum(np.nan_to_num(np.asarray(x["n3"], float), nan=0), 0)
    large = np.clip(np.nan_to_num(np.asarray(x["n4"], float), nan=0), 0, total)

    # M4+ are the reference detections. Under Gutenberg-Richter b=1,
    # each has nine M3-only counterparts before incomplete reporting.
    # Equal prior odds of full detection and uniform partial detection.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    detection = np.r_[1., (nodes + 1) / 2]
    prior = np.r_[0.5, weights / 4]
    share = 1 / (1 + 9 * detection)
    # Conditional binomial likelihood cancels unknown sequence intensity.
    evidence = (large[:, None] * np.log(share)
                + (total - large)[:, None] * np.log1p(-share))
    posterior = softmax(evidence + np.log(prior), axis=1)
    # Log expansion of observed M3+ abundance, relative to prior belief.
    expansion = np.log(10 * share)
    missing = np.sum((posterior - prior) * expansion, axis=1)
    return offset, np.column_stack((np.ones_like(offset), missing))


def predict(train, y, test):
    """Calibrate incumbent log odds using posterior evidence of missed M3 events."""
    offset, design = _features(train)
    target = np.asarray(y, float)
    precision = np.array([0.15, 0.3]) ** -2

    def objective(beta):
        eta = offset + design @ beta
        loss = np.logaddexp(0, (1 - 2 * target) * eta).sum()
        grad = design.T @ (expit(eta) - target)
        return loss + 0.5 * (precision * beta) @ beta, grad + precision * beta

    fit = minimize(objective, np.zeros(2), jac=True, method="BFGS")
    beta = fit.x if np.all(np.isfinite(fit.x)) else np.zeros(2)
    base, features = _features(test)
    return np.clip(expit(base + features @ beta), 1e-6, 1 - 1e-6)
