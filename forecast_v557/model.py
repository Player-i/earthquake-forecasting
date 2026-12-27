"""Unchanged V5.47 is the primary transfer; V5.56 remains secondary."""
import numpy as np

from forecast_v547.model import forecast as monthly
from forecast_v556.model import forecast as productivity


def forecast(times, n4, d, s, mc, days):
    if days != 30:
        raise ValueError("V5.57 is the original 30-day product only")
    out = monthly(times, n4, d, s, mc, days)
    second = productivity(times, n4, d, s, mc, days)
    out["v556"] = second["candidate"]
    for name in ("regime", "regime_down", "regime_up", "fixed_regime"):
        out[name] = second[name]
    np.testing.assert_allclose(out["v556"], .5*out["candidate"]+.5*out["regime"],
                               rtol=0, atol=1e-12)
    return out
