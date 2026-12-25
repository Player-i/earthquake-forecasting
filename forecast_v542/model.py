"""Integrate uncertainty in the recorded M4 fraction for the V5.41 mixture."""
import math

import numpy as np

from forecast_v538.model import posterior
from forecast_v541.model import forecast as previous, inclusion


def beta_nodes(a, b):
    """Normalized 32-point Gauss-Jacobi rule on [0,1] via Golub-Welsch."""
    # On [-1,1] the weight is (1-x)^(b-1) (1+x)^(a-1).
    # Eigenvector weights avoid forming an unnormalized Beta integral.
    alpha, beta = b-1, a-1
    total = alpha+beta
    k = np.arange(1,32,dtype=float)
    h = 2*k+total
    diag = np.r_[(beta-alpha)/(total+2), (beta-alpha)*total/(h*(h+2))]
    off = 2/h*np.sqrt(k*(k+alpha)*(k+beta)*(k+total)/((h-1)*(h+1)))
    x, vec = np.linalg.eigh(np.diag(diag)+np.diag(off,1)+np.diag(off,-1))
    weights = vec[0]**2
    return (x+1)/2, weights/weights.sum()


def forecast(times, n4, d, s, mc):
    """Average the two-rate and one-rate weekly M4 probabilities over q."""
    arms = previous(times,n4,d,s,mc)
    plugin = arms.pop("candidate")
    n = len(times)
    g = 10.**(min(4.,max(3.,mc))-4)
    q, weights = beta_nodes(n4+.1+g, n-n4+1.9-g)
    u = np.log1p(q*math.log1p(7/(s+.05))/(2+math.log1p(d/.05)))
    v = np.log1p(q*7/(35+d))
    j = np.arange(n+1)[:,None]
    one = -np.expm1(-(n+.25)*u)
    two = posterior(times,d) @ (-np.expm1(-(n-j+.25)*u-(j+.1)*v))
    w = inclusion(times,d)
    m4 = weights @ ((1-w)*one+w*two)
    return dict(candidate=np.array([plugin[0],m4]), previous=plugin, **arms)
