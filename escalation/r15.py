"""Ordinal regression for the seven-day maximum, with prior-centered cutpoints.

A common activity score shifts all three cumulative logits. Positive spacings
between them learn how quickly exceedance probabilities fall with magnitude.
The spacings share a regression with small threshold-specific deviations.
Fit the four disjoint maximum categories jointly with Gaussian shrinkage.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(frame, history):
    def col(name):
        return np.nan_to_num(np.asarray(frame[name], dtype=float), nan=0.)

    one = np.ones(len(frame))
    m = col("mag") - 5.5
    d = np.log1p(col("depth").clip(0) / 20) - .5
    a = np.log(col("age").clip(.05) / 2)
    wait = np.log1p((col("start") - col("age")).clip(0))
    n, k, h = [col(name) for name in ("n3", "n4", "n5")]
    l3, l4, l5 = np.log1p(n), np.log1p(k), np.log1p(h)
    ratio = l4 - np.log1p(.1*n)
    tail = l5 - np.log1p(.1*k)

    p = np.column_stack([col(name) for name in ("p4", "p5", "p6")])
    p = p.clip(1.e-10, 1 - 1.e-10)
    logits = np.log(p) - np.log1p(-p)
    # Moderate extreme prior log-odds spacings near saturation.
    gap = (.5 * (np.log(10.) - np.diff(logits, axis=1))).clip(1.2, 5.)
    base = np.log(np.expm1(gap))
    anchor = logits[:, 1]
    r = (anchor + np.log(10.)).clip(-6, 6)
    activity = [1.5*one, .5*r, .28*abs(r), .17*(r+2).clip(max=0),
                .6*m, .3*abs(m), .22*(m-1).clip(0),
                .45*d, .32*(d > 1), .23*np.log(col("radius").clip(1)/50),
                .45*a, .5*wait, .54*(l3-1.5), .3*(l3-2.5).clip(0),
                .52*l4, .3*(k > 0), .28*(l4-1.5).clip(0), .35*ratio,
                .36*l5, .25*(h > 0), .35*tail,
                .28*np.log1p(col("n6")), .16*np.log1p(col("n7")),
                .12*m*ratio, .10*d*(l3-1.5)]
    spacing = [.44*one, .16*m, .12*d, .11*r, .1*r.clip(0),
               .1*(l3-1.5), .15*ratio, .2*tail, .12*l5]
    if history:
        late = np.log1p((n-col("d1")).clip(0))
        late4 = np.log1p((k-col("d1_4")).clip(0))
        trend = late - np.log1p(.25*n)
        trend4 = late4 - np.log1p(.25*k)
        recent = np.log1p(col("recent")) - np.log1p(.06*n)
        quiet = np.log1p(8*(col("age")-col("last")).clip(0))
        peak = col("maxmag") - 4
        avg = col("avgmag") - 3.5
        energy = np.log1p(col("energy")) - np.log1p(.5*n)
        radial = col("radial") - .5
        activity.extend([.62*trend, .5*trend4, .6*recent,
                         .32*np.log1p(col("last6")), .35*(col("last6") > 0),
                         .35*(quiet-2), .25*(quiet < .7), .12*trend*peak,
                         .32*peak, .38*(peak-1.5-m).clip(0), .44*avg,
                         .32*energy, .66*radial, .4*(col("outer")-.5)])
        spacing.extend([.09*trend, .09*recent, .1*peak, .18*avg,
                        .1*energy, .14*radial])

    def design(columns):
        return np.nan_to_num(np.column_stack(columns)).clip(-4, 4)

    return design(activity), design(spacing), anchor, base


def predict(train, y, test):
    history = "recent" in train
    data = _features(train, history)
    X, Z = data[:2]
    size = X.shape[1]
    category = np.asarray(y, dtype=int).sum(axis=1)[:, None]
    boundaries = np.arange(3)
    crossed = category == boundaries + 1
    missed = category == boundaries
    interior = crossed[:, :2]

    def scores(params, features):
        x, z, anchor, base = features
        b = params[size:].reshape(3, -1)
        raw = base + np.einsum("ij,kj->ik", z, b[:1] + .5*b[1:])
        gaps = np.logaddexp(0., raw)
        mid = anchor + np.einsum("ij,j->i", x, params[:size])
        return np.column_stack((mid+gaps[:, 0], mid, mid-gaps[:, 1])), raw

    def objective(params):
        s, raw = scores(params, data)
        # P(bin j) = sigmoid(s[j-1]) * sigmoid(-s[j]) * sigmoid(raw[j-1])
        # for the interior bins. Outer bins only have one boundary.
        loss = (crossed*np.logaddexp(0., -s) + missed*np.logaddexp(0., s)).sum()
        loss += (interior*np.logaddexp(0., -raw)).sum()
        ds = (crossed | missed)*expit(s) - crossed
        dr = np.column_stack((ds[:, 0], -ds[:, 2]))*expit(raw) - interior*expit(-raw)
        dx = np.einsum("ij,i->j", X, ds.sum(axis=1))
        dz = np.einsum("ij,ik->kj", Z, dr)
        grad = np.concatenate((dx, dz.sum(axis=0), .5*dz.ravel()))
        return loss + .5*(params**2).sum(), grad + params

    initial = np.zeros(size + 3*Z.shape[1])
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options={"maxiter": 85, "ftol": 1.e-9})
    logits, _ = scores(fit.x, _features(test, history))
    return expit(logits).clip(1.e-10, 1 - 1.e-10)
