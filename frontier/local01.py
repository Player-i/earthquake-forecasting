"""Credibility adjustment of the supplied weekly exceedance probabilities."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


_CUTS = np.array([3.95, 4.95, 5.95])
_LOG10 = np.log(10.0)


def _field(frame, name):
    return np.asarray(frame[name], dtype=float)


def _history(frame):
    """Pool magnitude experience from the outside in, using disjoint areas."""
    def book(prefix):
        n = _field(frame, prefix + "3")
        return np.column_stack([
            n, _field(frame, prefix + "30d"),
            n * (_field(frame, prefix + "avg") - 3.0),
            *[_field(frame, prefix + k) for k in ("35", "4", "45", "5", "6")]
        ])

    local, wide, network = map(book, ("local", "wide", "netall"))
    ring, rest = wide - local, network - wide

    # The prior sample size rises with threshold. One large earthquake should
    # not determine a small area's long-term fraction of extreme events.
    ref = 10.0 ** -np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    prior = np.r_[0.39, ref]
    volume = np.array([35., 25., 45., 90., 180., 900.])
    for area, scale in ((rest, 6.), (ring, 2.), (local, 1.)):
        mass = volume * scale
        prior = (area[:, 2:] + mass * prior) / (area[:, :1] + mass)

    # Smooth the empirical tail with two estimates of the GR slope. The
    # conditional count ratios discount differences near the catalog floor.
    u35, u4, u45, u5, u6 = np.log(prior[:, 1:] / ref).T
    moment = 5.0 * (prior[:, 0] - 0.39)
    slope = 0.4 * moment + 0.3 * (u45 - u35) + 0.3 * (u5 - u4)
    anchor = 0.65 * u4 + 0.2 * moment + 0.15 * (2.0 * u35)

    def recent(area):
        # Posterior to prior intensity ratio with two expected claims.
        return np.log((area[:, 1] + 2.) / (area[:, 0] * (30. / 730.) + 2.))

    # The ring has eight times the area of the local disk. Use its density
    # as the mean of a weak gamma prior for the local event count.
    mean = 2.0 + ring[:, 0] / 8.
    rate = (local[:, 0] + 2.) / (1. + 2. / mean)
    history = np.column_stack([
        np.log(rate), np.log1p(ring[:, 0]), np.log1p(network[:, 0]),
        np.log1p(local[:, 1]), recent(local), recent(ring), recent(rest),
        anchor, slope, u35, u4, u5, u6
    ])
    return history


def _centers(history, net):
    # Use training cases alone. Partially pool networks with few cases.
    mean = history.mean(axis=0)
    return np.array([(history[net == r].sum(axis=0) + 30. * mean)
                     / (np.count_nonzero(net == r) + 30.) for r in range(10)])


def _design(frame, centers=None):
    net = np.asarray(frame["net"], dtype=int)
    history = _history(frame)
    if centers is None:
        centers = _centers(history, net)
    deviations = history - centers[net]
    rate, ring, network, count30, lift, nearby, far = np.clip(
        deviations[:, :7], -3.5, 3.5).T
    anchor, slope, floor, u4, u5, u6 = np.clip(
        deviations[:, 7:], -1.4, 1.4).T

    quiet = 1. / np.sqrt(np.maximum(1., _field(frame, "n3")))
    peak = np.maximum(_field(frame, "mag"), _field(frame, "maxmag"))
    log_area = 1.5 * np.log(np.clip(_field(frame, "radius") / 100., .05, 3.))
    region = np.eye(10)[net]
    designs, offsets, weights = [], [], []
    for j, key in enumerate(("q4", "q5", "q6")):
        q = np.clip(_field(frame, key), 1e-10, 1. - 1e-10)
        off = logit(q)
        first = (peak < _CUTS[j]).astype(float)
        # Estimated background share allows a different correction for
        # cases dominated by the current sequence versus past activity.
        bg = (history[:, 0] + log_area + np.log(7. / 730.)
              - (j + 1) * _LOG10 + history[:, 7] + j * history[:, 8])
        share = expit(bg - np.log(-np.log1p(-q)))
        tail = .65 * (anchor + j * slope) + .35 * (u4, u5, u6)[j]
        quality = np.clip(off + 2. + j * _LOG10, -3., 3.)
        # Each multiplier is a prior standard deviation on the log odds
        # scale. Most effects are common to all three exceedance levels.
        common = np.column_stack([
            np.full_like(q, .13), np.full_like(q, .085 * j),
            .05 * quality, .10 * (first - .75), .10 * (quiet - .5),
            .12 * rate, .07 * ring, .035 * network,
            .095 * count30, .20 * lift, .09 * nearby, .05 * far,
            .40 * tail, .20 * anchor, .16 * floor, .15 * j * slope,
            .35 * (share - .2), .14 * (quiet - .5) * rate,
            .15 * (quiet - .5) * lift, .22 * (quiet - .5) * tail,
            .05 * j * rate, .07 * j * lift,
        ])
        designs.append(np.column_stack([common, .10 * region, .055 * j * region]))
        offsets.append(off)
        weights.append((.36 + .24 * first) * (1. + .20 * j))
    return (np.vstack(designs), np.concatenate(offsets),
            np.concatenate(weights), centers)


def _fit(x, offset, w, target):
    # Diagonal preconditioning at the supplied forecast. Fractional
    # likelihood weights limit the influence of overlapping sequences.
    q = expit(offset)
    diag = 1. + np.einsum("ij,ij,i->j", x, x, w * q * (1. - q))
    scale = 1. / np.sqrt(diag)
    x *= scale

    def objective(beta):
        score = offset + np.einsum("ij,j->i", x, beta)
        loss = np.sum(w * (np.logaddexp(0., score) - target * score))
        penalty = beta / diag
        grad = np.einsum("ij,i->j", x, w * (expit(score) - target))
        return loss + .5 * np.sum(penalty * beta), grad + penalty

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 55, "ftol": 1e-10})
    return scale * fit.x


def predict(train, y, test):
    """Return nested probabilities of a weekly M4+, M5+, and M6+ event."""
    if not len(train) or not len(test):
        p = np.column_stack([_field(test, key) for key in ("q4", "q5", "q6")])
    else:
        x, offset, weights, centers = _design(train)
        target = (np.asarray(y)[None, :] >= _CUTS[:, None]).ravel()
        beta = _fit(x, offset, weights, target)
        new, prior, _, _ = _design(test, centers)
        change = np.einsum("ij,j->i", new, beta)
        p = expit(prior + 1.25 * np.tanh(change / 1.25)).reshape(3, -1).T
    return np.minimum.accumulate(np.clip(p, 1e-10, 1. - 1e-10), axis=1)
