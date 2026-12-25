"""Rescale the integrated exposure of the weekly controls to the actual window."""
import math
import numpy as np

from forecast_v538.model import posterior
from forecast_v541.model import inclusion


def controls(times,n4,d,s,mc,days):
    n = len(times)
    if not (0<d<=s and 0<=n4<=n and int(n4)==n4 and days>0
            and np.isfinite([d,s,mc,days]).all()):
        raise ValueError("Invalid issue inputs")
    f = math.log1p(days/(s+.05))
    h = math.log1p(d/.05)
    share = (n4+.1+10.**(min(4.,max(3.,mc))-4))/(n+2)
    q = np.array([1.,share])
    u = np.log1p(q*f/(2+h))
    v = np.log1p(q*days/(35+d))
    j = np.arange(n+1)[:,None]
    a = -np.expm1(-(n+.25)*u)
    mix = posterior(times,d) @ (-np.expm1(-(n-j+.25)*u - (j+.1)*v))
    w = inclusion(times,d)
    return dict(nested=a, persistent=mix, ungated=a+w*(mix-a),
                gate=a+max(0.,2*w-1)*(mix-a))
