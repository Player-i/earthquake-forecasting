"""Regularized model output statistics for three exceedance forecasts."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _history(frame):
    # Log survival anomalies per magnitude unit. Separate the bottom of the
    # catalogue, where reporting can change, from the slope above magnitude 4.
    def smooth(prefix, parent, mass, upper_mass):
        n, half, four, mid, five = (
            frame[prefix + j].to_numpy(dtype=float)
            for j in ('3', '35', '4', '45', '5')
        )
        return (
            (half + mass * parent[0]) / (n + mass),
            (four + mass * parent[1]) / (n + mass),
            (mid + upper_mass * parent[2]) / (four + upper_mass),
            (five + upper_mass * parent[3]) / (four + upper_mass),
        )

    def anomalies(rates):
        a, b, c, d = (np.log(r / ref) for r, ref in zip(rates, base))
        return np.column_stack((.8*a + .6*b, .9*c + .55*d, b - 2*a))

    base = (10**-.5, .1, 10**-.5, .1)
    network = smooth('netall', base, 500, 65)
    wide = smooth('wide', network, 200, 35)
    local = smooth('local', wide, 65, 15)
    broad = anomalies(network)
    near = .7*anomalies(local) + .3*anomalies(wide)
    return broad, near - broad


def _features(frame, history, reference):
    def get(key):
        return frame[key].to_numpy(dtype=float)

    def bound(x, limit):
        return limit * np.tanh(x / limit)

    def recent(area):
        return np.log((get(area+'30d') + 3) / (get(area+'3') * (30/730) + 3))

    network = get('net').astype(int)
    groups = np.eye(8)[network]
    broad, contrast = history
    # Compare the current network to its training climatology, then the
    # neighbourhood to its contemporaneous network.
    shift = bound(broad - reference[network], .95)
    contrast = bound(contrast, .95)

    # Background exposure assuming uniform density within each annulus.
    r2 = np.clip(get('radius')/100, .02, 3)**2
    local, wide = get('local3'), get('wide3')
    inner = local + .5
    outer = np.maximum(wide - local, 0) + 4
    events = inner * np.minimum(r2, 1) + outer * np.maximum(r2-1, 0) / 8
    log_background = np.log(events * (7/730) * .1)
    focus = bound(np.log(8*inner/outer), 2.5)
    burst = bound(.7*recent('local') + .3*recent('wide'), 2)
    peak = np.maximum(get('maxmag'), get('mag'))

    blocks, offsets, weights = [], [], []
    for step, k in enumerate(('4', '5', '6')):
        def probability(source):
            return np.clip(get(source+k), 1e-8, 1-1e-8)

        q = probability('q')
        z = logit(q)
        offsets.append(z)
        repeat = (peak >= float(k)-.05).astype(float)
        weights.append(1 - .35*repeat)
        # Model reliability and ensemble spread on a bounded scale so that
        # one nearly zero ensemble member cannot dominate the adjustment.
        level = bound(z + 1.5 + 2*step, 3)
        et = bound(logit(probability('et')) - z, 2.5)
        prior = bound(logit(probability('p')) - z, 2.5)
        gap = log_background - step*np.log(10.) - np.log(-np.log1p(-q))
        one = np.ones_like(q)
        terms = [
            .12*one, .13*one*(step == 1), .18*one*(step == 2),
            .045*level, .11*repeat, .035*repeat*level,
            .065*et, .05*prior, .04*np.abs(et-prior),
            .05*bound(gap, 3), .085*bound(np.logaddexp(0, gap), 2.5),
            .045*focus, .095*burst,
        ]
        for low, high, curvature in (shift.T, contrast.T):
            # Share information between cutoffs. Allow additional tilt at
            # higher cutoffs without fitting an independent magnitude-6 model.
            terms.extend([
                .45*low, .23*high, .24*curvature,
                .35*step*(.4*low + .6*high), .14*step*(high-low),
                .16*repeat*low,
            ])
        blocks.append(np.column_stack([*terms, .115*groups, .09*step*groups]))
    return np.vstack(blocks), np.concatenate(offsets), np.concatenate(weights)


def predict(train, y, test):
    history = _history(train)
    net = train['net'].to_numpy(dtype=int)
    reference = np.zeros((8, 3))
    for j in range(8):
        subset = history[0][net == j]
        if len(subset):
            reference[j] = np.median(subset, axis=0)

    x, offset, weight = _features(train, history, reference)
    target = (np.asarray(y)[None, :] >= np.array([3.95, 4.95, 5.95])[:, None]).ravel()
    # Feature multipliers are prior standard deviations of log-odds effects.
    # Diagonal Fisher scaling improves conditioning without changing the prior.
    q = expit(offset)
    scale = np.sqrt(1 + np.einsum('ij,ij,i->j', x, x, weight*q*(1-q)))
    x /= scale

    def objective(b):
        z = offset + np.einsum('ij,j->i', x, b)
        loss = np.sum(weight * (np.logaddexp(0, z) - target*z))
        residual = weight * (expit(z) - target)
        grad = np.einsum('i,ij->j', residual, x) + b/scale**2
        return loss + .5*np.sum((b/scale)**2), grad

    fit = minimize(objective, np.zeros(x.shape[1]), method='L-BFGS-B',
                   jac=True, options={'maxiter': 42, 'ftol': 1e-10})
    xt, base, _ = _features(test, _history(test), reference)
    delta = np.einsum('ij,j->i', xt, fit.x/scale)
    # Temper corrections under distribution shift, then pool any crossings.
    a, b, c = expit(base + 1.5*np.tanh(delta/1.7)).reshape(3, -1)
    mean = (a+b+c)/3
    first = np.maximum(np.maximum(a, (a+b)/2), mean)
    last = np.minimum(np.minimum(c, (b+c)/2), mean)
    return np.column_stack((first, np.clip(a+b+c-first-last, last, first), last))
