"""Transient response to unexpected recent activity within a released catalog."""
import math

import numpy as np

from forecast_v539.model import forecast as prior


def forecast(times, n4, d, s, mc):
    """Apply a declining excess intensity to the V5.39 weekly survival."""
    result = prior(times, n4, d, s, mc)
    floor = result.pop("candidate")
    n = len(times)
    # Under the Omori model conditional on n, this fraction of reports
    # would fall in the trailing week. There is no unexplained excess
    # until a full week of history is available.
    extra = 0.
    if d > 7:
        fraction = math.log1p(7/(d-7+.05))/math.log1p(d/.05)
        excess = max(0., np.count_nonzero(np.asarray(times) > d-7)-n*fraction)
        # Integrate a pulse with initial rate excess/14 and half-life 7 days
        # over [s,s+7). The unobserved gap only ages the pulse.
        extra = excess * 2.**(-(s-d)/7)/(4*math.log(2.))
    share = (n4+.1+10.**(min(4., max(3., mc))-4))/(n+2)
    q = np.array([1., share])
    candidate = floor+(1-floor)*(-np.expm1(-q*extra))
    return dict(candidate=candidate, floor=floor, **result)
