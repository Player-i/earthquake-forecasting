"""Grouped weekly survival with exponential frailty and recent-arrival contrasts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    net = np.eye(5)[col("net").astype(int)] - .2
    n, m, peak, depth = map(col, ("n3", "mag", "maxmag", "depth"))
    n35, n4, n45, n5 = map(col, ("n35", "n4", "n45", "n5"))
    # The rarest prior estimates M4 intensity without saturation on busy days.
    rate = -100 * np.log1p(-np.clip(col("p6"), 1e-7, .999999))
    base = np.log(rate)
    size = np.log(n / 4)
    richness = np.log((n4 + .6) / (.1 * n + .6))
    floor = np.clip(col("minmag") - 3, 0, 1)
    # Compare short and long exposure windows with pseudo-counts for small groups.
    def pace(count, exposure, total=n):
        return np.log((count + .5) / (exposure * total + .5))

    day2 = pace(n - col("d1"), .2)
    tail = pace(col("recent"), .04)
    last = col("last")
    x = np.column_stack((
        np.ones(len(n)), .55 * net, .40 * (m - 4), .35 * (peak - 3.5),
        .30 * np.maximum(peak - m, 0), .30 * np.log(np.maximum(col("radius"), 1) / 50),
        .25 * np.arcsinh(depth / 30), .4 * (depth > 70),
        .35 * (base + 2), .55 * size, .35 * np.log1p(n35), .50 * richness,
        .30 * np.log1p(n45), .28 * np.log1p(n5), .2 * np.log(col("energy") / n),
        .55 * floor, .5 * (col("avgmag") - 3.4), .45 * col("sdmag"),
        .55 * day2, .45 * pace(n4 - col("d1_4"), .2, n4),
        .55 * tail, .35 * pace(col("last6"), .04),
        .45 * (last - 1), .5 * np.exp(6 * (last - 2)),
        .35 * col("first"), .35 * col("peakday"), .5 * col("conc"),
        .65 * (col("radial") - .5), .4 * col("outer"), .35 * col("peakr"),
        .28 * col("dr"), .2 * col("drift"), .15 * net * size[:, None],
        .2 * net * richness[:, None], .2 * floor * size
    ))
    # A more strongly pooled deviation from the tenfold drop per magnitude.
    z = np.column_stack((
        np.full(len(n), .35), .18 * net, .13 * (m - 4), .13 * (peak - 3.5),
        .10 * size, .15 * richness, .20 * floor, .10 * tail, .15 * (depth > 70)
    ))
    return base, np.nan_to_num(x), np.nan_to_num(z)


def predict(train, y, test):
    thresholds = np.array([3.45, 3.95, 4.45, 4.95, 5.45, 5.95])
    weight = np.array([.15, 1., .4, 1., .4, 1.])
    labels = np.asarray(y)[:, None] >= thresholds
    gap = thresholds - 3.95
    data = _design(train)
    i = data[1].shape[1]
    j = i + data[2].shape[1]

    def logits(params, design):
        base, x, z = design
        common = base + np.einsum("ij,j->i", x, params[:i])
        slope = np.einsum("ij,j->i", z, params[i:j]) - np.log(10)
        return common[:, None] + slope[:, None] * gap + .22 * params[j:]

    def objective(params):
        # Mixing Poisson intensity over unit-mean exponential frailty gives
        # survival 1/(1 + intensity), hence logistic exceedance probabilities.
        eta = logits(params, data)
        loss = np.sum(weight * (np.logaddexp(0., eta) - labels * eta))
        residual = weight * (expit(eta) - labels)
        grad = np.concatenate((
            np.einsum("ij,i->j", data[1], residual.sum(axis=1)),
            np.einsum("ij,i->j", data[2], np.einsum("ij,j->i", residual, gap)),
            .22 * residual.sum(axis=0)
        ))
        return loss + .5 * np.sum(params ** 2), grad + params

    fit = minimize(objective, np.zeros(j + len(gap)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 95, "ftol": 1e-10})
    p = expit(logits(fit.x, _design(test))[:, 1::2])
    return np.minimum.accumulate(np.clip(p, 1e-8, 1 - 1e-8), axis=1)
