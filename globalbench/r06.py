"""Omori recalibration with partially pooled magnitude and depth effects."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame, history, plates):
    def column(name, default=0.0):
        values = np.asarray(frame[name], dtype=float)
        return np.where(np.isfinite(values), values, default)

    offset = logit(np.clip(column("omori", 0.1), 1e-5, 1 - 1e-5))
    mag = np.clip(column("mag", 5) - 5, -1.1, 3)
    depth = np.clip(column("depth", 20), 0, 700)
    # A smooth transition around the lower edge of shallow seismicity.
    deep = depth**2 / (depth**2 + 70**2) - 0.1
    n3 = np.clip(column("n3", 1), 0, 1e6)
    n4 = np.clip(column("n4"), 0, n3)

    # With a unit normal penalty, feature multipliers set prior log-odds
    # scales. Allow more variation in shared effects than in local slopes.
    terms = [
        np.full(len(frame), 1.5),
        0.45 * offset,
        0.35 * np.log1p(n3),
        0.25 * np.log1p(n4),
        0.65 * mag,
        0.85 * deep,
        0.30 * mag * deep,
    ]
    if history:
        late = n3 - np.clip(column("d1_3"), 0, n3)
        terms.append(0.35 * np.log1p(late))

    if plates:
        # Fade the nearest segment's influence away from the boundary.
        near = np.exp(-np.maximum(column("border", 1e5), 0) / 150)
        for kind in ("subduction", "transform", "spreading"):
            weight = near * np.clip(column(kind), 0, 1)
            terms.extend((0.30 * weight, 0.14 * weight * mag,
                          0.20 * weight * deep))

    return offset, np.column_stack(terms)


def predict(train, y, test):
    history = "d1_3" in train
    plates = "border" in train
    offset, x = _design(train, history, plates)
    y = np.asarray(y, dtype=float).reshape(-1)

    def objective(beta):
        z = offset + x @ beta
        loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (beta @ beta)
        return loss, x.T @ (expit(z) - y) + beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    new_offset, new_x = _design(test, history, plates)
    return np.clip(expit(new_offset + new_x @ fit.x), 1e-7, 1 - 1e-7)
