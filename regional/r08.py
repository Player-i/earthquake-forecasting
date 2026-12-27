"""Pooled log-odds corrections to the Omori forecasts with random tanh features."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame):
    def col(key):
        return frame[key].to_numpy(dtype=float)

    n, m, d = col("n3"), col("n4"), col("d1")
    mag, peak = col("mag"), col("maxmag")
    net = (col("net")[:, None] == np.arange(5)).astype(float)
    ln = np.log1p
    features = np.column_stack([
        mag - 5, peak - 4, np.maximum(peak - mag, 0),
        ln(np.maximum(0, col("depth")) / 10) - 1, ln(col("radius")) - 4,
        ln(n) - 1.5, ln(m), ln(col("n35")), ln(col("n45")), ln(col("n5")),
        ln(n - d), ln(m - col("d1_4")), ln(col("recent") * 4),
        ln(col("last6")), np.sqrt(col("first")), col("last") - 1,
        -np.log(2.04 - col("last")), col("peakday") - 1,
        (ln(n - d) - ln(d) + 1), ln(col("energy")) - 1,
        2 * (col("avgmag") - 3.5), 2 * (col("minmag") - 3),
        col("sdmag"), col("drift") * .5, col("radial") - .5,
        col("outer") - .5, col("peakr") - .5, col("dr") * .5, col("conc") - .5,
        m == 0, n == 1, col("last6") > 0, peak > mag,
    ])
    x = np.clip(np.nan_to_num(features), -3.5, 3.5)
    rng = np.random.default_rng(808)
    w = rng.normal(size=(x.shape[1], 72)) / np.sqrt(x.shape[1])
    hidden = np.tanh(np.einsum("ij,jk->ik", x, w) + rng.normal(0, .7, 72))
    # Network-specific slopes for productivity and magnitude completeness.
    local = np.einsum("ij,ik->ijk", net, x[:, [0, 5, 6, 20, 21]]).reshape(len(n), 25)
    p = frame[["p4", "p5", "p6"]].to_numpy(dtype=float)
    base = logit(np.clip(p, 1e-7, .9999))
    common = np.column_stack([np.ones_like(n) * 2, x, net * 1.6, local * .45,
                              hidden * .38, np.clip(base[:, 0] + 2, -4, 4)])
    specific = np.column_stack([np.ones_like(n) * 1.6, net * .72,
                                x[:, [0, 1, 3, 5, 6, 10, 12, 20]] * .43])
    return common, specific, base, np.maximum(mag, peak)


def predict(train, y, test):
    x, z, offset, seen = _design(train)
    cuts = np.arange(4, 7) - .05
    targets = np.asarray(y)[:, None] >= cuts
    weight = np.where(seen[:, None] < cuts, 1., .6)
    k = x.shape[1]

    def scores(params, x, z, offset):
        shared = np.einsum("ij,j->i", x, params[:k])
        return offset + shared[:, None] + np.einsum("ij,jk->ik", z, params[k:].reshape(-1, 3))

    def objective(params):
        logits = scores(params, x, z, offset)
        loss = np.sum(weight * (np.logaddexp(0, logits) - targets * logits))
        error = weight * (expit(logits) - targets)
        g = np.einsum("ij,i->j", x, error.sum(axis=1))
        h = np.einsum("ij,ik->jk", z, error)
        return loss + 6 * (params @ params), np.r_[g, h.ravel()] + 12 * params

    fit = minimize(objective, np.zeros(k + 3 * z.shape[1]), jac=True,
                   method="L-BFGS-B", options={"maxiter": 100, "ftol": 1e-8})
    pred = expit(scores(fit.x, *_design(test)[:3]))
    return np.minimum.accumulate(np.clip(pred, 1e-9, 1 - 1e-9), axis=1)
