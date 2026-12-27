"""Test whether strain and fault style jointly explain residual M4+ risk.

GPS and GSRM describe the same deformation field. Pool their estimates
before fitting, so GPS alone can teach the model how to use strain before
GSRM coverage begins. Horizontal extension may matter more in normal
regimes, shortening in thrust regimes, and shear in strike-slip regimes.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _measurements(frame):
    def column(name):
        return frame[name].to_numpy(dtype=float)

    gps = column("gps_ok") / np.sqrt(
        1 + (column("gps_distance") / 100) ** 2 + (column("gps_misfit") / 4) ** 2
    )
    grid = 0.8 * column("grid_ok")
    total = gps + grid
    denom = np.where(total > 0, total, 1.0)

    def strain(source):
        shear = np.clip(column(source + "_shear"), 0, 500)
        dilation = column(source + "_dilation")
        # Bound the sign-sensitive component in weak or noisy fields.
        return np.column_stack((
            np.log1p(shear / 20),
            dilation / np.hypot(25 + shear, dilation),
        ))

    pooled = (gps[:, None] * strain("gps") + grid[:, None] * strain("grid"))
    pooled /= denom[:, None]
    quality = np.minimum(1.0, total)

    coherence = column("fm_coherence")
    fault = np.column_stack((
        column("fm_normal") - column("fm_thrust"),
        column("fm_strike"),
        coherence,
    ))
    proximity = column("fm_ok") / np.sqrt(1 + (column("fm_dist") / 150) ** 2)
    return pooled, quality, fault, proximity


def _center(values, weights):
    return (weights @ values) / max(weights.sum(), 1e-12)


def _design(data, strain_mean, fault_mean):
    strain, quality, fault, proximity = data
    shear, dilation = (strain - strain_mean).T
    extension, strike, coherence = (fault - fault_mean).T
    regime = proximity * (0.5 + 0.5 * fault[:, 2])
    joint = quality * regime
    # Column multipliers are prior standard deviations in log odds.
    return np.column_stack((
        0.075 * quality * shear,
        0.100 * quality * dilation,
        0.090 * regime * extension,
        0.110 * regime * strike,
        0.090 * proximity * coherence,
        0.125 * joint * dilation * extension,
        0.085 * joint * shear * strike,
        0.055 * joint * shear * extension,
    ))


def predict(train, y, test):
    observed = _measurements(train)
    strain_mean = _center(observed[0], observed[1])
    fault_mean = _center(observed[2], observed[3])
    x = _design(observed, strain_mean, fault_mean)
    offset = logit(train["p"].to_numpy(dtype=float))

    def objective(beta):
        eta = offset + x @ beta
        loss = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * (beta @ beta)
        return loss, x.T @ (expit(eta) - y) + beta

    fit = minimize(objective, np.zeros(x.shape[1]), method="BFGS", jac=True)
    future = _design(_measurements(test), strain_mean, fault_mean)
    correction = 0.35 * np.tanh((future @ fit.x) / 0.35)
    return expit(logit(test["p"].to_numpy(dtype=float)) + correction)
