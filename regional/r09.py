"""Intermittent weekly demand with pooled magnitude increments."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame, k):
    def col(key):
        return frame[key].to_numpy(dtype=float)

    n, m = col("n3"), col("n4")
    peak = np.maximum(col("mag"), col("maxmag"))
    # Shrink noisy recent counts toward a fraction of the 48-hour total.
    def pace(count, fraction):
        return np.log((count + 1) / (fraction * n + 1))

    p = col(f"p{k}")
    if k > 4:
        p = p / np.maximum(col(f"p{k-1}"), 1e-10)
    offset = logit(np.clip(p, 1e-7, 1 - 1e-7))
    network = (col("net")[:, None] == np.arange(5))
    volume = np.log1p(n) - 1.5
    size = col("mag") - 5
    late = pace(n - col("d1"), .2)
    features = np.column_stack([
        np.ones(len(n)), .35 * network, .35 * size,
        .35 * np.log(np.maximum(col("radius"), 1) / 50),
        .24 * np.log1p(np.maximum(col("depth"), 0) / 20),
        .48 * volume, .48 * np.log1p(m), .28 * np.log1p(col("n5")),
        .4 * pace(col("n35"), .32), .28 * pace(col("n45"), .032),
        .65 * (col("avgmag") - 3.4), .35 * (col("minmag") - 3),
        .3 * (col("maxmag") - 4), .22 * np.maximum(peak - k, 0),
        .2 * (peak >= k - .05), .4 * late,
        .32 * pace(col("recent"), .04), .23 * pace(col("last6"), .04),
        .3 * np.log((m - col("d1_4") + 1) / (.2 * m + 1)),
        .35 * (col("last") - 1), .4 * col("first"),
        .2 * col("peakday"), .4 * col("conc"),
        .65 * (col("radial") - .5), .32 * (col("outer") - .5),
        .18 * np.maximum(volume, 0) * late,
        .15 * volume[:, None] * network,
        .25 * (offset + 2), .28 * np.maximum(offset, 0),
        .22 * np.full_like(n, k == 6),
    ])
    return offset, np.clip(np.nan_to_num(features), -4, 4)


def predict(train, y, test):
    result = []
    for levels, shrink in [((4,), 1.), ((5, 6), 2.)]:
        rows, targets, offsets = [], [], []
        for k in levels:
            at_risk = np.ones(len(y), bool) if k == 4 else y >= k - 1.05
            base, x = _design(train, k)
            rows.append(x[at_risk])
            offsets.append(base[at_risk])
            targets.append(y[at_risk] >= k - .05)
        x = np.vstack(rows)
        base, target = np.concatenate(offsets), np.concatenate(targets)
        scale = np.sqrt(shrink + .25 * np.einsum("ij,ij->j", x, x))

        def objective(w):
            beta = w / scale
            z = base + np.einsum("ij,j->i", x, beta)
            loss = np.logaddexp(0., z).sum() - z[target].sum()
            grad = np.einsum("ij,i->j", x, expit(z) - target)
            return loss + .5 * shrink * (beta @ beta), (grad + shrink * beta) / scale

        fit = minimize(objective, np.zeros_like(scale), method="L-BFGS-B",
                       jac=True, options={"maxiter": 60})
        for k in levels:
            base, x = _design(test, k)
            result.append(expit(base + np.einsum("ij,j->i", x, fit.x / scale)))
    return np.clip(np.cumprod(np.column_stack(result), axis=1), 1e-9, 1 - 1e-9)
