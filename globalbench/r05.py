"""Omori calibration with partially pooled magnitude ratios and detection proxies."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _values(frame, name):
    return np.asarray(frame[name], dtype=float)


def _tail_rate(train, low, high):
    # Cap the influence of prolific sequences on the reference magnitude mix.
    total = _values(train, low)
    weight = 20.0 / (20.0 + total)
    return (5.0 + weight @ _values(train, high)) / (50.0 + weight @ total)


def _mix(total, upper, rate):
    # Beta posterior odds relative to the reference, with two prior successes.
    lower = np.maximum(total - upper, 0.0)
    return np.log1p(upper / 2.0) - np.log1p(lower * rate / (2.0 * (1.0 - rate)))


def _small_excess(total, n3, gap):
    # With b=1, each event above 2.95 predicts this many between cut and 2.95.
    # Pool the two disjoint counts toward that ratio, even for very narrow gaps.
    ratio = np.expm1(np.log(10.0) * gap)
    prior = 3.0 * (1.0 + ratio)
    below = np.maximum(total - n3, 0.0)
    excess = np.log((below + prior) / (ratio * n3 + prior))
    return np.where(gap > 0.0, np.clip(excess, -3.0, 3.0), 0.0)


def predict(train, y, test):
    rate4 = _tail_rate(train, 'n3', 'n4')
    rate5 = _tail_rate(train, 'n4', 'n5')

    def design(frame):
        def col(name):
            return _values(frame, name)

        n3, n4, n5 = col('n3'), col('n4'), col('n5')
        offset = logit(np.clip(col('omori'), 1e-6, 1.0 - 1e-6))
        # Feature multipliers are prior standard deviations in log odds.
        # Allow the count slope to change around one expected M4 event.
        features = [
            1.5 * np.ones(len(frame)),
            0.30 * (offset + 2.0),
            0.50 * np.log(n3),
            0.30 * np.log1p(rate4 * n3),
            0.55 * _mix(n3, n4, rate4),
            0.30 * _mix(n4, n5, rate5),
            0.35 * (col('mag') - 5.0),
            0.25 * np.log1p(np.maximum(col('depth'), 0.0) / 30.0),
            0.18 * np.log(col('radius') / 20.0),
        ]
        if 'cut' in train:
            gap = np.clip(2.95 - col('cut'), 0.0, 6.0)
            n, first, first3 = col('n'), col('d1'), col('d1_3')
            late3 = np.maximum(n3 - first3, 0.0)
            # Overall small-event abundance proxies for local completeness.
            # Its recovery on day two indicates early catalog saturation.
            early = _small_excess(first, first3, gap)
            late = _small_excess(np.maximum(n - first, 0.0), late3, gap)
            features.extend([
                0.15 * gap,
                0.35 * _small_excess(n, n3, gap),
                0.25 * (late - early),
                0.35 * np.log((late3 + 1.0) / (0.25 * first3 + 1.0)),
            ])
        if 'border' in train:
            features.extend([
                0.20 * np.exp(-col('border') / 100.0),
                0.20 * col('subduction'),
                0.20 * col('spreading'),
            ])
        return offset, np.column_stack(features)

    offset, x = design(train)
    target = np.asarray(y, dtype=float).reshape(-1)

    def objective(coef):
        z = offset + x @ coef
        loss = np.sum(np.logaddexp(0.0, z) - target * z) + 0.5 * (coef @ coef)
        return loss, x.T @ (expit(z) - target) + coef

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    baseline, predictors = design(test)
    return np.clip(expit(baseline + predictors @ fit.x), 1e-8, 1.0 - 1e-8)
