"""Two-stage additive model for seven-day exceedance hazards.

The first fit updates the Omori log cumulative hazards using one correction
function for all magnitudes and a shared adjustment to the GR slope. Then,
holding that fit fixed, estimate separate corrections for first crossings
and repeats. Each correction pools slopes across magnitudes with small
threshold-specific deviations. Gaussian penalties pull sparse groups back
to the pooled prediction. Feature multipliers set prior scales in log
hazard units. All feature transforms are row-local.
"""

import numpy as np
from scipy.optimize import minimize


def _features(frame, history):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    def pos(name):
        return np.maximum(col(name), 0.)

    n3, n4, n5, n6 = map(pos, ('n3', 'n4', 'n5', 'n6'))
    counts = np.column_stack((n4, n5, n6))
    p = np.column_stack([col(k) for k in ('p4', 'p5', 'p6')])
    offset = np.log(-np.log1p(-np.clip(p, 1e-12, 1. - 1e-12)))
    mag = col('mag') - 5.5
    age = np.maximum(pos('age'), .05)
    lag = np.log(np.maximum(pos('start'), age) / age)
    depth = np.log((pos('depth') + 10.) / 30.)
    small = np.log1p(n3) - np.log(3.)
    large = np.log1p(n4)
    excess = np.log1p(n5) - np.log1p(.1 * n4)
    one = np.ones(len(frame))

    # Broad linear effects plus regularized hinges for curvature.
    common = [
        .65 * one, .34 * mag, .20 * np.maximum(mag, 0.),
        .22 * depth, .14 * np.maximum(depth - 1., 0.),
        .15 * np.log((pos('radius') + 10.) / 60.),
        .28 * np.log(age / 2.), .30 * lag,
        .42 * small, .23 * np.maximum(small - 1.4, 0.),
        .42 * large, .20 * np.maximum(large - 1.5, 0.),
        .24 * excess, .20 * (offset[:, 0] + 2.),
    ]
    state = [.32 * one, .16 * mag, .11 * depth, .13 * small,
             .15 * large, .12 * excess]

    if history:
        # Pseudocounts damp noisy timing contrasts for short sequences.
        late = np.log1p(np.maximum(n3 - pos('d1'), 0.)) - np.log1p(.16 * n3)
        late4 = np.log1p(np.maximum(n4 - pos('d1_4'), 0.)) - np.log1p(.16 * n4)
        recent = np.log((.4 + pos('recent')) / (.4 + .03 * n3))
        last6 = np.log((.5 + pos('last6')) / (.5 + .03 * n3))
        elapsed = np.clip(pos('last') / age, 0., 1.) - .5
        peak = col('maxmag') - 3.2 - np.log10(np.maximum(n3, 1.))
        energy = np.log1p(pos('energy')) - np.log1p(.6 * n3)
        common.extend([
            .40 * late, .34 * late4, .36 * recent, .19 * last6,
            .55 * elapsed, .27 * peak, .35 * (col('avgmag') - 3.5),
            .18 * energy, .65 * (col('radial') - .5),
            .35 * (col('outer') - .5),
        ])
        state.extend([.16 * late, .15 * recent, .14 * peak])

    def expand(columns):
        values = np.nan_to_num(np.column_stack(columns), nan=0.)
        return np.repeat(np.clip(values, -4., 4.), 3, axis=0)

    level = np.tile(np.arange(3), len(frame))
    pooled = np.column_stack((expand(common), .32 * level))
    # At each threshold, allow a local intercept and a local change
    # in calibration slope, centered near that threshold's usual scale.
    indicators = np.eye(3)[level]
    strength = np.clip(offset.ravel() + 2. + np.log(10.) * level, -4., 4.)
    local = np.column_stack((expand(state), .25 * indicators,
                             .09 * strength[:, None] * indicators))
    return offset.ravel(), pooled, local, counts.ravel() > 0.


def _linear(x, beta):
    return np.einsum('ij,j->i', x, beta)


def _fit(x, offset, y):
    """Penalized Bernoulli likelihood with complementary log-log link."""
    if not len(y) or not np.any(y):
        return np.zeros(x.shape[1])

    # Diagonal scaling based on expected information at the prior.
    h0 = np.exp(np.clip(offset, -40., 6.))
    info = h0 ** 2 / np.expm1(h0)
    scale = np.sqrt(1. + np.einsum('i,ij,ij->j', info, x, x))

    def objective(b):
        beta = b / scale
        h = np.exp(np.clip(offset + _linear(x, beta), -45., 35.))
        prob = -np.expm1(-h)
        loss = np.sum((1. - y) * h - y * np.log(prob))
        residual = h * (1. - y / prob)
        grad = np.einsum('i,ij->j', residual, x)
        return loss + .5 * beta.dot(beta), (grad + beta) / scale

    fit = minimize(objective, np.zeros(len(scale)), jac=True,
                   method='L-BFGS-B', options={'maxiter': 45, 'ftol': 1e-9})
    return fit.x / scale


def predict(train, y, test):
    """Return nested M4+, M5+, M6+ probabilities for each test row."""
    history = 'recent' in train.columns
    base, x, z, repeat = _features(train, history)
    out, xt, zt, repeat_t = _features(test, history)
    target = np.asarray(y, dtype=float).ravel()

    beta = _fit(x, base, target)
    base += _linear(x, beta)
    out += _linear(xt, beta)
    for reached in (False, True):
        rows = repeat == reached
        apply = repeat_t == reached
        delta = _fit(z[rows], base[rows], target[rows])
        out[apply] += _linear(zt[apply], delta)

    probs = -np.expm1(-np.exp(np.clip(out.reshape(-1, 3), -35., 5.)))
    return np.minimum.accumulate(np.clip(probs, 1e-12, 1. - 1e-12), axis=1)
