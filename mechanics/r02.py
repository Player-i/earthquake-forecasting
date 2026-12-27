"""GPS strain may distinguish regions with different M4+ odds at fixed p.

Shear and signed dilation describe loading, and their interaction allows
shear to matter differently in extension and compression. Discount strain
estimates from distant or poorly fitting stations. Give coverage and fit
quality weaker direct effects to account for differences in sampling.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _gps(frame):
    ok = frame["gps_ok"].to_numpy(dtype=float)
    distance = frame["gps_distance"].to_numpy() / 100.0
    misfit = frame["gps_misfit"].to_numpy() / 3.0
    quality = ok / np.sqrt(1 + distance**2 + misfit**2)
    shear = np.clip(np.arcsinh(frame["gps_shear"].to_numpy() / 30.0), 0, 4)
    dilation = np.clip(np.arcsinh(frame["gps_dilation"].to_numpy() / 30.0), -3, 3)
    return ok, distance, misfit, quality, shear, dilation


def predict(train, y, test):
    ok, distance, misfit, quality, shear, dilation = _gps(train)
    if not np.any(ok):
        return test["p"].to_numpy().copy()

    mean_s = np.average(shear, weights=quality)
    mean_d = np.average(dilation, weights=quality)
    mean_dist = np.average(np.arctan(distance), weights=ok)
    mean_fit = np.average(np.arctan(misfit), weights=ok)

    def design(valid, dist, error, q, s, d):
        s, d = s - mean_s, d - mean_d
        # Column scales are prior standard deviations in log odds.
        return np.column_stack((
            0.16 * q * s,
            0.10 * q * d,
            0.07 * q * np.abs(d),
            0.06 * q * s * d,
            0.09 * valid * (np.arctan(dist) - mean_dist),
            0.09 * valid * (np.arctan(error) - mean_fit),
            0.10 * valid,
        ))

    x = design(ok, distance, misfit, quality, shear, dilation)
    center = x.mean(axis=0)
    x -= center
    offset = logit(train["p"].to_numpy())

    def objective(beta):
        eta = offset + x @ beta
        loss = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * (beta @ beta)
        return loss, x.T @ (expit(eta) - y) + beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    correction = (design(*_gps(test)) - center) @ fit.x
    return expit(logit(test["p"].to_numpy()) + correction)
