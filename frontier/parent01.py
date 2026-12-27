"""Partial pooling of log cumulative hazard corrections to the Omori prior."""

import numpy as np
from scipy.optimize import minimize


def predict(train, y, test):
    levels = np.arange(3.5, 6.1, .5)
    weights = np.array([.35, 1., .4, 1., .4, 1.])

    def design(frame):
        x = {k: frame[k].to_numpy(dtype=float) for k in frame.columns}
        net = np.eye(10)[x['net'].astype(int)]
        n, k = x['n3'], x['n4']
        m = x['mag'] - 4.5
        a, b = np.log1p(n) - 1.5, np.log1p(k) - .5
        late = np.log((n - x['d1'] + 1) / (.2*n + 1))
        recent = np.log((x['recent'] + .4) / (.04*n + .4))
        tail = np.log((x['n35'] + 1) / (.32*n + 1))
        peak = x['maxmag'] - 3.6
        mean = x['avgmag'] - 3.45
        one = np.ones(len(n))
        # Feature multipliers are prior standard deviations of the corrections.
        common = np.column_stack((
            1.5*one, .65*m, .55*a, .6*b, .45*late, .32*recent, .3*tail,
            .35*peak, .45*mean, .38*(x['minmag']-3), .2*x['sdmag'],
            .25*np.log1p(x['energy']), .22*np.log1p(x['n45']),
            .2*np.log1p(x['n5']), .3*np.log1p(k-x['d1_4']),
            .3*x['first'], .35*(x['last']-1), .2*(x['peakday']-.5),
            .18*x['drift'], .22*x['conc'], .35*(x['radial']-.5),
            .22*x['outer'], .2*(x['peakr']-.5), .15*x['dr'],
            .27*np.log1p(x['depth']/30), .3*np.log(x['radius']/50),
            .25*np.maximum(peak-m-.9, 0), .2*np.maximum(m-.5, 0),
            .22*np.maximum(a-1, 0), .14*late*np.tanh(a),
            .45*net, .22*net*m[:, None], .18*net*a[:, None],
            .18*net*b[:, None], .14*net*late[:, None]))
        # Allow magnitude-frequency slopes to differ by network and sequence.
        slope = np.column_stack((.38*one, .16*m, .12*a, .12*b, .17*peak,
                                 .24*mean, .13*tail, .12*late, .24*net))
        first = np.maximum(x['mag'], x['maxmag'])[:, None] < levels - .05
        regime = np.column_stack((.25*one, .13*m, .13*a, .14*peak, .16*net))
        p = frame[['p4', 'p5', 'p6']].to_numpy(dtype=float)
        h4, h5, h6 = np.log(-np.log1p(-np.clip(p, 1e-10, 1-1e-12))).T
        offset = np.column_stack((1.5*h4-.5*h5, h4, (h4+h5)/2, h5,
                                  (h5+h6)/2, h6))
        return offset, [(common, one[:, None]), (slope, levels-4),
                        (regime, first.astype(float))]

    offset, blocks = design(train)
    hits = np.asarray(y)[:, None] >= levels - .05
    # Diagonal scaling for the optimizer. Keep the design factored by task.
    info = weights*np.minimum(np.exp(offset), .6)
    scales = [1 + .2**2*info.sum(0)]
    for X, task in blocks:
        scales.append(1 + np.einsum('ij,ij,i->j', X, X, (info*task**2).sum(1)))
    split = np.cumsum(list(map(len, scales)))[:-1]
    scale = np.concatenate(scales)**-.5

    def linear(w, offset, blocks):
        bias, *coefs = np.split(w, split)
        eta = offset + .2*bias
        for (X, task), coef in zip(blocks, coefs):
            eta += np.einsum('ij,j->i', X, coef)[:, None]*task
        return eta

    def objective(v):
        w = v*scale
        hazard = np.exp(np.clip(linear(w, offset, blocks), -40, 40))
        prob = -np.expm1(-hazard)
        loss = np.sum(weights*np.where(hits, -np.log(prob), hazard))
        d = weights*hazard*(1-hits/prob)
        grad = [.2*d.sum(0)]
        for X, task in blocks:
            grad.append(np.einsum('ij,i->j', X, (d*task).sum(1)))
        return loss + .5*(w @ w), scale*(np.concatenate(grad)+w)

    fit = minimize(objective, np.zeros_like(scale), jac=True, method='L-BFGS-B',
                   options={'maxiter': 65, 'ftol': 1e-9})
    eta = linear(fit.x*scale, *design(test))[:, 1::2]
    pred = -np.expm1(-np.exp(np.clip(eta, -40, 40)))
    return np.minimum.accumulate(np.clip(pred, 1e-10, 1-1e-10), axis=1)
