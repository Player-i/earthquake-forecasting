"""Fixed weekly predictions from a mixture of integrated Omori kernels."""
import math
import numpy as np

P = np.array([.55, 1., 1.45])
PRIOR = np.array([.2, .6, .2])


def exposure(a, b):
    """Integral of each unscaled kernel in days, including the p=1 limit."""
    if not (0 <= a < b < math.inf):
        raise ValueError("Invalid exposure")
    log_ratio = math.log1p((b-a)/(a+.05))
    return np.array([log_ratio if p == 1 else
                     (a+.05)**(1-p)*math.expm1((1-p)*log_ratio)/(1-p)
                     for p in P])


SCALE = math.log(21)/exposure(0, 1)


def forecast(d, s, mc, times, magnitudes):
    """Inputs are attached post-mainshock reports only. Ages in days."""
    t, m = np.asarray(times, float), np.asarray(magnitudes, float)
    if (t.ndim != 1 or t.shape != m.shape or not np.isfinite(m).all()
            or not np.isfinite([d, s, mc]).all() or not 0 < d <= s
            or not ((t > 0) & (t <= d)).all()):
        raise ValueError("Invalid history or issue timing")
    large = m >= 2.95
    small = (m >= 2.45) & ~large
    n, n4 = int(large.sum()), int((m >= 3.95).sum())
    h = SCALE*exposure(0, d)
    f = SCALE*exposure(s, s+7)
    q4 = (n4+.1+10**(min(4., max(3., mc))-4))/(n+2)
    q = np.array([1., q4])
    probs = -np.expm1(-(n+.25)*np.log1p(np.outer(f/(2+h), q)))

    def log_kernel(mask):
        return mask.sum()*np.log(SCALE) - P*np.log(t[mask]+.05).sum()

    core = np.log(PRIOR) + log_kernel(large) - (n+.25)*np.log(2+h)
    aux = log_kernel(small) - small.sum()*np.log(h)

    def mixture(log_weight):
        w = np.exp(log_weight-log_weight.max())
        return (w/w.sum()) @ probs

    return dict(adaptive=mixture(core+.5*aux), no_small=mixture(core),
                static=PRIOR @ probs, nested=probs[1])
