"""Synthetic checks of regime evidence, probabilities, and the fixed blend."""
import math

import numpy as np
import pytest
from scipy.integrate import quad

from forecast_v545.horizon import controls
from forecast_v547.model import forecast as reference
from forecast_v556.model import _regimes, forecast


@pytest.mark.parametrize("times,n4,d,s,mc,days", [
    ([], 0, 14., 14.2, 3., 7.),
    ([.2, 3., 13., 14., 15., 26., 28.], 2, 28., 29., 2.8, 7.),
    ([1., 33., 49., 51., 51., 62.5], 1, 63., 63.1, 3.5, 7.),
])
def test_direct_integration(times, n4, d, s, mc, days):
    """Integrate the original point-process likelihood in A independently."""
    tau = d - 2*days
    # Include the point exactly at tau in the old regime.
    shape = len(times) + .25
    q = [.1, .1]
    q[0] = 1.
    q[1] = (n4+.1+10.**(min(4., max(3., mc))-4.))/(len(times)+2)
    den = 0.
    num = np.zeros(2)
    evidence = []
    arms = []
    for prior, c in zip([.25,.5,.25], [.25,1.,4.]):
        def kernel(t):
            return (c if t > tau else 1.) / (t+.05)
        h = quad(kernel, 0, d, points=[tau] if tau>0 else None,
                 epsabs=1e-11, epsrel=1e-11)[0]
        event = math.prod(kernel(t) for t in times)
        def joint(a):
            # Gamma density normalizer is common and cancels.
            return a**(shape-1)*math.exp(-(2+h)*a)*event
        z = quad(joint, 0, np.inf, epsabs=1e-30, epsrel=1e-10)[0]
        mass = prior*z
        evidence.append(mass)
        den += mass
        future = quad(kernel,s,s+days)[0]
        p = np.array([quad(lambda a: joint(a)*(-math.expm1(-a*future*qi)),
                           0,np.inf,epsabs=1e-30,epsrel=1e-10)[0]/z for qi in q])
        arms.append(p)
        num += mass*p
    ww, pp = _regimes(np.asarray(times,dtype=float),n4,d,s,mc,days)
    np.testing.assert_allclose(ww,np.asarray(evidence)/den,rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(pp,np.array(arms),rtol=1e-9,atol=1e-12)
    out = forecast(times,n4,d,s,mc,days)
    np.testing.assert_allclose(out["regime"],num/den,rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(out["candidate"],.5*(reference(times,n4,d,s,mc,days)["candidate"]+num/den),
                               rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(pp[1], controls(times,n4,d,s,mc,days)["nested"],rtol=1e-12,atol=1e-12)


def test_likelihood_updates_in_expected_direction():
    # Equal n and exposure, but a burst in the recent regime.
    early = np.linspace(.2, 10., 100)
    recent = np.linspace(49.1, 62.9, 100)
    w_old, _ = _regimes(early,0,63.,63.1,3.,7.)
    w_new, _ = _regimes(recent,0,63.,63.1,3.,7.)
    assert w_old[0] > w_new[0]
    assert w_old[2] < w_new[2]
    assert w_old[0] > .5 and w_new[2] > .5


def test_finite_nested_large_sample():
    t = np.r_[np.geomspace(.01, 49., 300), np.linspace(49.001,63., 200)]
    result = forecast(t,9,63.,63.1,3.,7.)
    assert set(result)=={"candidate","regime","regime_down","regime_up","fixed_regime"}
    for pair in result.values():
        assert 0 <= pair[1] <= pair[0] <= 1
        assert np.isfinite(pair).all()


@pytest.mark.parametrize("t,n4,d,s,mc,days", [
    ([0.],0,63.,63.,3.,7.),
    ([63.1],0,63.,64.,3.,7.),
    ([2.],2,63.,63.,3.,7.),
    ([2.],0,13.,13.,3.,7.),
    ([2.],0,63.,62.,3.,7.),
    ([float("nan")],0,63.,63.,3.,7.),
])
def test_reject_invalid_histories(t,n4,d,s,mc,days):
    with pytest.raises(ValueError):
        forecast(t,n4,d,s,mc,days)
