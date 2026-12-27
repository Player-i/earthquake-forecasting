"""Fault regime and tensor agreement may modify M4+ odds differently
for shallow and deep events, and across levels of prior hazard.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _inputs(frame):
    offset = logit(frame["p"].to_numpy(dtype=float))
    depth = np.log1p(np.maximum(frame["depth"].to_numpy(dtype=float), 0) / 10)
    covered = frame["fm_ok"].to_numpy(dtype=float)
    mech = frame[["fm_thrust", "fm_normal", "fm_strike", "fm_coherence"]]
    return offset, depth, covered, mech.to_numpy(dtype=float)


def predict(train, y, test):
    inputs = _inputs(train)
    offset, depth, covered, mech = inputs
    # Center where prior odds are most sensitive to a correction.
    weight = expit(offset) * expit(-offset)
    prior_center = np.average(offset, weights=weight)
    depth_center = np.average(depth, weights=weight)
    support = weight * covered
    mech_center = (support @ mech) / max(support.sum(), 1e-12)

    def features(prior, log_depth, ok, mechanism):
        hazard = np.tanh((prior - prior_center) / 2)
        deep = np.tanh(log_depth - depth_center)
        regime = ok[:, None] * (mechanism - mech_center)
        # Scales are prior standard deviations on the log-odds scale.
        return np.column_stack((
            0.15 * ok, 0.18 * deep, 0.40 * regime,
            0.22 * regime * deep[:, None],
            0.22 * regime * hazard[:, None],
        ))

    x = features(*inputs)
    center = np.average(x, weights=weight, axis=0)
    x -= center

    def objective(beta):
        score = offset + x @ beta
        loss = np.sum(np.logaddexp(0, score) - y * score)
        grad = x.T @ (expit(score) - y)
        return loss + 0.5 * (beta @ beta), grad + beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    target = _inputs(test)
    correction = (features(*target) - center) @ fit.x
    return expit(target[0] + correction)
