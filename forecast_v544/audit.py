"""Independent quadrature of the gated V5.43 weekly forecast from issue inputs."""
import math

import numpy as np
from scipy.special import logsumexp, roots_jacobi


def independent(times, n4, d, s, mc):
    """Return M3+ and M4+ weekly probabilities without using model internals."""
    ages = np.asarray(times, dtype=float)
    if (ages.ndim != 1 or not (0 < d <= s < math.inf) or not math.isfinite(mc)
            or not ((0 < ages) & (ages <= d)).all()
            or not 0 <= n4 <= ages.size or int(n4) != n4):
        raise ValueError("Invalid issue history")
    n = ages.size
    a, b = .25, .1
    rate = 2 + math.log((d+.05)/.05)
    future = math.log((s+7.05)/(s+.05))
    # Scale the two Gamma rates by their exposures, then integrate out their
    # sum. The fraction of the first component has a Beta(a,b) measure.
    # The remaining degree-n polynomial requires ceil((n+1)/2) nodes.
    nodes, weights = roots_jacobi(n//2+1, b-1, a-1)
    x = (1+nodes)/2
    log_weights = np.log(weights/weights.sum())
    rising = math.fsum(math.log1p(b/(k+a)) for k in range(n))

    def log_relative(q):
        # Joint density of history and zero future hits in the two-rate
        # model, divided by the one-rate density of the history alone.
        r = rate+q*future
        h = 35+d+7*q
        factors = (x[:, None]*(rate/r)
                   + np.outer(1-x, ages+.05)*(rate/h))
        return (rising + a*math.log(rate/r) + b*math.log(35/h)
                + logsumexp(log_weights+np.log(factors).sum(axis=1)))

    log_bf = log_relative(0.)
    weight = max(0., math.tanh(log_bf/2))
    share = (n4+.1+10.**min(0., max(-1., mc-4)))/(n+2)

    def probability(q):
        base = -math.expm1(-(n+a)*math.log1p(q*future/rate))
        background = -math.expm1(log_relative(q)-log_bf)
        return base + weight*(background-base)

    return np.array([probability(1.), probability(share)])
