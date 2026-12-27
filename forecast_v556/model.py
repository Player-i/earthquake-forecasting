"""A piecewise-constant productivity multiplier on the Omori kernel.

The change time and multiplier prior are fixed before assessment. A common
Gamma productivity is integrated exactly, so every released M3+ observation
is counted once. Model uncertainty is averaged over the three hypotheses.
A robust, fixed half blend with V5.47 is the primary forecast.
"""
import math

import numpy as np

from forecast_v547.model import forecast as reference


FACTORS = np.array([.25, 1., 4.])
PRIOR = np.array([.25, .50, .25])
ALPHA = .25
BETA = 2.
C = .05


def _validated(times, n4, d, s, mc, days):
    t = np.asarray(times, dtype=float)
    if (t.ndim != 1 or not np.isfinite([n4, d, s, mc, days]).all()
            or not 0 < 2*days <= d <= s or int(n4) != n4
            or not 0 <= n4 <= len(t)
            or not ((0 < t) & (t <= d)).all()):
        raise ValueError("Invalid released history or horizon")
    return t


def _regimes(t, n4, d, s, mc, days):
    """Return posterior model weights and the nested forecast arms."""
    n = len(t)
    tau = d - 2*days
    k = int(np.count_nonzero(t > tau))
    # The risk set is the entire observed post-mainshock interval (0, d].
    # Only (tau,d] has its exposure and event intensities scaled by c.
    total = math.log1p(d / C)
    recent = math.log1p((d-tau) / (tau+C))
    rate0 = BETA + total
    change = (FACTORS-1.) * recent / rate0
    rates = rate0 * (1. + change)
    shape = ALPHA + n
    # Fixed-mark likelihood terms cancel in the three Bayes factors.
    log_mass = np.log(PRIOR) + k*np.log(FACTORS) - shape*np.log1p(change)
    weights = np.exp(log_mass - np.logaddexp.reduce(log_mass))

    # The current regime continues into the original target interval.
    # There is no observation and no likelihood contribution from the gap.
    exposure = FACTORS * math.log1p(days / (s+C))
    share = (n4 + .1 + 10.**(min(4., max(3., mc)) - 4.)) / (n+2)
    q = np.array([1., share])
    hit = -np.expm1(-shape*np.log1p(exposure[:, None] * q / rates[:, None]))
    return weights, hit


def forecast(times, n4, d, s, mc, days):
    t = _validated(times, n4, d, s, mc, days)
    weights, hit = _regimes(t, n4, d, s, mc, days)
    regime = weights @ hit
    old = reference(t, n4, d, s, mc, days)["candidate"]
    return dict(candidate=.5*old+.5*regime,
                regime=regime,
                regime_down=hit[0],
                regime_up=hit[2],
                fixed_regime=PRIOR @ hit)
