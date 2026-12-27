"""Actuarial credibility estimates and a pooled logistic additive model."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


_CUT = np.array([3.95, 4.95, 5.95])
_EPS = 1e-10


def _probs(frame, prefix):
    values = np.column_stack([frame[prefix + k] for k in "456"])
    return np.clip(values.astype(float, copy=False), _EPS, 1 - _EPS)


def _design(frame, prior):
    def col(name):
        return np.asarray(frame[name], dtype=float)[:, None]

    # Estimate tail fractions at three spatial scales. Each wider estimate
    # supplies pseudo-observations for the next, less precise local estimate.
    def fraction(low, high, reference, strength):
        rates = []
        rate = reference
        for region, multiplier in zip(("netall", "wide", "local"), (4, 2, 1)):
            mass = multiplier * strength
            rate = (col(region + high) + mass * rate) / (col(region + low) + mass)
            rates.append(np.log(rate / reference))
        return rates

    net, wide, local = fraction("3", "4", .1, 60)
    tail_net, tail_wide, tail = fraction("35", "45", .1, 45)
    _, _, upper = fraction("4", "5", .1, 35)
    _, _, lower = fraction("3", "35", 10 ** (-.5), 60)

    def recent_rate(region):
        expected = col(region + "3") * (30 / 730)
        return np.log((col(region + "30d") + 3) / (expected + 3))

    n = col("n3")
    seed = col("mag")
    maximum = col("maxmag")
    gap = _CUT - np.maximum(seed, maximum)
    first = (gap > 0).astype(float)
    step = _CUT - _CUT[0]
    offset = logit(prior)
    features = [np.ones_like(n) * .2, .12 * step, .06 * (step == 2)]

    # A coefficient with unit prior variance gives each term the log-odds
    # scale specified here. Linear B-splines have constant tails.
    def spline(x, start, width, size, sd):
        t = np.clip((x - start) / width, 0, size - 1)
        for j in range(size):
            features.append(sd * np.maximum(1 - np.abs(t - j), 0))

    spline(offset, -10, 2.5, 6, .095)
    spline(gap, -1, .75, 6, .085)
    spline(np.log(n), 0, 1.5, 5, .065)
    spline(maximum - seed, -2, 1, 5, .06)

    # Allow reporting regimes to differ, sharing the intercept and a
    # magnitude trend within each network across all its observations.
    for network in range(8):
        indicator = col("net") == network
        features.extend((.125 * indicator, .075 * indicator * step))

    local_count = col("local3")
    radius = np.maximum(col("radius"), 1)
    background = ((local_count + 1) * 7 / 730 * (radius / 100) ** 1.5
                  * .1 * 10 ** (-step))
    share = background / (background - np.log1p(-prior))
    features.extend((
        .065 * np.log1p(local_count / 30),
        .055 * np.log1p(col("wide3") / 200),
        .07 * np.log(9 * (local_count + 10) / (col("wide3") + 90)),
        .12 * np.tanh(recent_rate("local")),
        .095 * np.tanh(recent_rate("wide")),
        .24 * share,
        .125 * share * first,
        .14 * np.tanh(net),
        .15 * np.tanh(wide - net),
        .24 * np.tanh(local - wide),
        .15 * np.tanh(lower - .5 * tail),
        .12 * np.tanh(tail_net),
        .15 * np.tanh(tail_wide - tail_net),
        .16 * np.tanh(tail - tail_wide),
        .145 * np.tanh(local) * step,
        .17 * np.tanh((tail + upper) / 2) * step,
        .14 * np.tanh(local) * first,
    ))

    # Modulate corrections by evidence from the current sequence and by
    # disagreement between the two physical forecasts and the blend.
    late = (n - col("d1") + 1) / (n + 2)
    features.extend((
        .1 * first,
        .085 * first * step,
        .085 * np.tanh(seed - _CUT),
        .09 * np.tanh(maximum - _CUT),
        .095 * np.tanh(np.log(radius / 50)),
        .065 * np.log1p(np.maximum(col("depth"), 0) / 20),
        .13 * (late - .5),
        .105 * (col("last") - 1),
        .12 * (col("outer") - .5),
        .08 * (col("peakday") - 1),
        .1 * np.tanh((col("avgmag") - col("localavg")) * np.sqrt(n)),
    ))
    for prefix in ("et", "p"):
        diff = np.tanh((logit(_probs(frame, prefix)) - offset) / 2)
        features.extend((.17 * diff, .105 * diff * first))

    x = np.empty((*prior.shape, len(features)))
    for j, feature in enumerate(features):
        x[:, :, j] = feature
    return x.reshape(offset.size, -1), offset.ravel(), first.ravel()


def predict(train, y, test):
    """Fit one ridge correction to all three nested event indicators."""
    q = _probs(test, "q")
    if not len(test) or not len(train):
        return q

    x, offset, first = _design(train, _probs(train, "q"))
    target = (np.asarray(y)[:, None] >= _CUT).astype(float).ravel()
    # Correlated outcomes contribute less than three independent records.
    weight = .48 + .37 * first
    mu = expit(offset)
    information = weight * mu * (1 - mu)
    center = np.einsum("i,ij->j", information, x) / information.sum()
    center[0] = 0
    x -= center

    def objective(beta):
        z = offset + np.einsum("ij,j->i", x, beta)
        loss = np.sum(weight * (np.logaddexp(0, z) - target * z))
        residual = weight * (expit(z) - target)
        grad = np.einsum("i,ij->j", residual, x)
        return loss + .5 * np.sum(beta ** 2), grad + beta

    fit = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B",
                   jac=True, options={"maxiter": 32, "ftol": 1e-10})
    del x
    xt, base, _ = _design(test, q)
    delta = np.einsum("ij,j->i", xt - center, fit.x)
    p = expit(base + .8 * delta).reshape(q.shape)

    # Equal-weight isotonic projection for three ordered probabilities.
    a, b, c = p.T
    mean = (a + b + c) / 3
    high = np.maximum(np.maximum(a, (a + b) / 2), mean)
    low = np.minimum(np.minimum(c, (b + c) / 2), mean)
    mid = np.clip(a + b + c - high - low, low, high)
    return np.clip(np.column_stack((high, mid, low)), _EPS, 1 - _EPS)
