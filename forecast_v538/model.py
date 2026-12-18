"""Integrate two latent rates and uncertain assignment of each observed event."""
import math
import numpy as np


def gamma_log_mass(shape, rate, count, exposure):
    """Log integral of x^count exp(-x exposure) against a Gamma density."""
    return (math.lgamma(shape+count)-math.lgamma(shape)
            - shape*math.log1p(exposure/rate)-count*math.log(rate+exposure))


def posterior(times, d):
    """Return probabilities of k persistent parents, k=0,...,n."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not (0 < d < math.inf) or not ((0 < t) & (t <= d)).all():
        raise ValueError("Outside the released history")
    # For event i, its intensity factor is A/(t_i+.05) + B.
    # Coefficient j multiplies A^(n-j) B^j. No assignment sampling.
    logcoef = np.zeros(1)
    for age in t:
        burst = np.append(logcoef-math.log(age+.05), -np.inf)
        constant = np.insert(logcoef, 0, -np.inf)
        logcoef = np.logaddexp(burst, constant)
    h = math.log1p(d/.05)
    n = len(t)
    weights = logcoef + np.array([
        gamma_log_mass(.25, 2., n-j, h) + gamma_log_mass(.1, 35., j, d)
        for j in range(n+1)])
    w = np.exp(weights-weights.max())
    return w/w.sum()


def predict(times, n4, d, s, mc):
    if not (0 < d <= s < math.inf and math.isfinite(mc) and
            0 <= n4 <= len(times) and int(n4)==n4):
        raise ValueError("Invalid forecast inputs")
    weights = posterior(times, d)
    n = len(times)
    q4 = (n4+.1+10**(min(4., max(3.,mc))-4))/(n+2)
    q = np.array([1.,q4])
    u = np.log1p(q*math.log1p(7/(s+.05))/(2+math.log1p(d/.05)))
    v = np.log1p(q*7/(35+d))
    j = np.arange(n+1)[:,None]
    log_survival = -(n-j+.25)*u - (j+.1)*v
    return dict(persistent=weights @ (-np.expm1(log_survival)),
                floor=-np.expm1(log_survival[0]),
                nested=-np.expm1(-(n+.25)*u))
