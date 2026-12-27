"""Penalized linear splines for the log of the seven-day cumulative hazard."""

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize


def _design(frame, history):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    p = np.clip(col("omori"), 1e-8, 1 - 1e-8)
    offset = np.log(-np.log1p(-p))
    blocks = [np.ones((len(frame), 1))]
    penalties = [np.array([[0.25]])]

    def curve(x, knots, scale):
        # Hat functions give constant extrapolation beyond either end.
        grid = np.asarray(knots, dtype=float)
        ident = np.eye(len(grid))
        x = np.clip(np.nan_to_num(x), grid[0], grid[-1])
        blocks.append(np.column_stack([np.interp(x, grid, v) for v in ident]))
        curvature = np.diff(ident, n=2, axis=0)
        penalties.append((ident + 8 * curvature.T @ curvature) / scale**2)

    n3 = col("n3")
    curve(offset, [-9, -7, -5, -3, -1, 1, 3], 1.1)
    curve(col("mag"), [4, 5, 6, 7, 8, 9], 1.5)
    curve(np.log1p(np.maximum(0, col("depth")) / 10), [0, 1, 2, 3, 4], 0.7)
    curve(np.log(np.maximum(n3, 1)), [0, 1, 2, 3, 4, 5, 6, 7], 1.6)

    if history:
        productivity = col("energy")
        n = col("n")
        # Compare recent activity with a uniform rate over the observed window.
        age = np.maximum(col("age"), 1e-6)
        expected = n * (-np.expm1(-4 * age)) / (4 * age)
        tempo = np.log((0.5 + col("recent")) / (0.5 + expected))
        curve(tempo, [-4, -3, -2, -1, 0, 1, 2], 0.85)
        spread = (col("radial") - 0.5) * n / (n + 2)
        curve(spread, [-0.5, -0.25, 0, 0.25, 0.5], 0.5)
    else:
        # Approximate the productivity sum at the lower edge of each bin.
        # Counts are nested, so each threshold adds only the weight increment.
        productivity = (0.2 * n3 + 0.8 * col("n4") + 4 * col("n5")
                        + 20 * col("n6") + 100 * col("n7"))

    size = np.log((1 + productivity) / (1 + 0.4 * n3))
    curve(size, [-1, 0, 1, 2, 3, 4, 5], 0.85)
    return offset, np.column_stack(blocks), block_diag(*penalties)


def predict(train, y, test):
    history = "recent" in train
    offset, x, penalty = _design(train, history)
    test_offset, z, _ = _design(test, history)
    if not len(x):
        return -np.expm1(-np.exp(test_offset))
    center = x[:, 1:].mean(axis=0)
    x[:, 1:] -= center
    z[:, 1:] -= center
    y = np.asarray(y, dtype=float)

    def objective(beta):
        eta = offset + np.einsum("ij,j->i", x, beta)
        # Linear continuation of the negative log likelihood at extreme hazards.
        capped = np.clip(eta, -40, 6)
        h = np.exp(capped)
        loss = (1 - y) * h - y * np.log(-np.expm1(-h))
        score = (1 - y) * h - y * h / np.expm1(h)
        shrink = penalty @ beta
        value = loss.sum() + score @ (eta - capped) + 0.5 * beta @ shrink
        return value, np.einsum("ij,i->j", x, score) + shrink

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 160, "ftol": 1e-10})
    eta = np.clip(test_offset + np.einsum("ij,j->i", z, fit.x), -40, 6)
    return np.clip(-np.expm1(-np.exp(eta)), 1e-8, 1 - 1e-8)
