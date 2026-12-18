"""Give the persistent rate a separate prior for the recorded M4 share."""
import math

import numpy as np

from forecast_v538.model import posterior
from forecast_v545.model import forecast as slope


def forecast(times, n4, d, s, mc, days):
    """Keep the V5.38 M3 intensity. Modify thinning only, after inference."""
    old = slope(times, n4, d, s, mc, days)["candidate"]
    n = len(times)
    g = 10.**(min(4., max(3., mc))-4)
    q0 = (n4+.1+g)/(n+2)
    q1 = (n4+2*g)/(n+2)
    # Columns: M3, candidate M4, and both-components correction M4.
    a = np.array([1., q0, q1])
    b = np.array([1., q1, q1])
    u = np.log1p(a*math.log1p(days/(s+.05))/(2+math.log1p(d/.05)))
    v = np.log1p(b*days/(35+d))
    j = np.arange(n+1)[:,None]
    active = -np.expm1(-(n-j+.25)*u - (j+.1)*v)
    probs = posterior(times,d) @ active
    return dict(candidate=probs[:2], both=probs[[0,2]], slope=old)
