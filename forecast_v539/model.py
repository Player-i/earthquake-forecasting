"""Weekly V5.29 forecast with the preregistered V5.38 zero-count floor."""
import math

import numpy as np

from forecast_v538.model import predict as v538


def forecast(times, n4, d, s, mc):
    """Return P(M3+), P(M4+) for the original week beginning at s days.

    All observations up to d are assigned to the declining component.
    Zero assigned persistent events leave its Gamma shape at 0.1 and
    update its rate to 35+d. The gap from d to s supplies no exposure.
    """
    # V5.38 validates the released history and supplies only the comparator.
    persistent = v538(times, n4, d, s, mc)["persistent"]
    n = len(times)
    share = (n4 + .1 + 10.**(min(4., max(3., mc)) - 4.)) / (n + 2)
    q = np.array([1., share])
    rate = 2. + math.log1p(d / .05)
    week = math.log1p(7. / (s + .05))
    log_quiet = -(n + .25) * np.log1p(q * week / rate)
    log_floor = -.1 * np.log1p(q * 7. / (35. + d))
    return dict(candidate=-np.expm1(log_quiet + log_floor),
                nested=-np.expm1(log_quiet),
                persistent=persistent)
