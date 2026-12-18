"""Small synthetic histories only."""
import math

import numpy as np
import pytest
from scipy.special import roots_genlaguerre

from forecast_v545.horizon import controls
from forecast_v546.model import forecast as prior
from forecast_v547.model import forecast


def joint(times, d, s, days, q, enabled):
    """Direct product quadrature over A and B, including prior normalizers."""
    a,wa = roots_genlaguerre(16,-.75)
    b,wb = roots_genlaguerre(16,-.9)
    r = 2+math.log((d+.05)/.05)+q*math.log((s+days+.05)/(s+.05))
    h = 35+(2+q)*days if enabled else 35
    z = np.outer(wa,wb)*(2/r)**.25*(35/h)**.1
    for t in times:
        z *= a[:,None]/(r*(t+.05)) + (b[None,:]/h if enabled and t>d-2*days else 0.)
    return z.sum()


@pytest.mark.parametrize("times,n4,mc", [([],0,3),([94],0,3.2),([.02,94,94.1,154],2,4.5),
                                       ([143]*15,1,2.5)])
def test_independent_integral(times,n4,mc):
    out = forecast(times,n4,154,154.05,mc,30)
    def masses(q):
        return np.array([joint(times,154,154.05,30,q,e) for e in (False,True)])
    history = masses(0)
    share = (n4+.1+10.**np.clip(mc-4,-1,0))/(len(times)+2)
    for i,q in enumerate((1.,share)):
        zero = masses(q)
        assert out["candidate"][i] == pytest.approx(1-zero.sum()/history.sum(),abs=1e-12)
        assert out["always_local"][i] == pytest.approx(1-zero[1]/history[1],abs=1e-12)


def test_full_exposure_matches_original():
    args = [.1,.4,59],1,60.,60.3,3.5,30
    out = forecast(*args)
    old = controls(*args)
    np.testing.assert_allclose(out["candidate"],old["ungated"],atol=1e-13,rtol=0)
    np.testing.assert_allclose(out["always_local"],old["persistent"],atol=1e-13,rtol=0)
    ref = prior(*args)
    np.testing.assert_array_equal(out["slope"],ref["slope"])
    np.testing.assert_array_equal(out["split"],ref["candidate"])


@pytest.mark.parametrize("t,d,s", [([155],154,155),([1],59,60),([1],154,153)])
def test_causal(t,d,s):
    with pytest.raises(ValueError):
        forecast(t,0,d,s,3,30)
