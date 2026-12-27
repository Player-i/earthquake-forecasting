"""Outcome-free checks against separate integration and V5.47."""
import itertools
import math

import numpy as np
import pytest
from scipy.integrate import quad

from forecast_v547.model import forecast as v547
from forecast_v551.model import forecast, shape_exposure, HALF_LOG


def brute(times, n4, d, s, mc, days):
    """Independent enumeration of every assignment to the two components."""
    q = np.array([1.,(n4+.1+10**(min(4.,max(3.,mc))-4))/(len(times)+2)])
    ha = math.log1p(d/.05)
    wa = math.log1p(days/(s+.05))

    def moment(shape, rate, power, exposure):
        return math.exp(math.lgamma(shape+power)-math.lgamma(shape) +
                        shape*math.log(rate)-(shape+power)*math.log(rate+exposure))

    base = moment(.25,2,len(times),ha)*np.prod([1/(u+.05) for u in times])
    a = np.array([moment(.25,2,len(times),ha+v*wa)*
                  np.prod([1/(u+.05) for u in times]) for v in q])
    den = .5*base
    num = .5*a
    for k in (-HALF_LOG,0,HALF_LOG):
        norm = quad(lambda x: math.exp(k*x),-2,0)[0]/2
        fn = lambda t: math.exp(k*min((t-d)/days,1))/norm if t>d-2*days else 0.
        hb = quad(fn,d-2*days,d)[0]
        wb = quad(fn,s,s+days,points=([d+days] if s<d+days<s+days else None))[0]
        for assignment in itertools.product([0,1],repeat=len(times)):
            j = sum(assignment)
            coefficient = np.prod([fn(u) if c else 1/(u+.05)
                                   for u,c in zip(times,assignment)])
            den += (coefficient*moment(.25,2,len(times)-j,ha)*
                    moment(.1,35,j,hb)/6)
            for i,v in enumerate(q):
                num[i] += (coefficient*moment(.25,2,len(times)-j,ha+v*wa)*
                           moment(.1,35,j,hb+v*wb)/6)
    return 1-num/den


@pytest.mark.parametrize("times,n4,d,s,mc,days", [
    ([],0,60,60,3,30),
    ([1,2,30,40,59,60],1,60,61,3.5,30),
    ([4,30,58,98],1,100,150,3.1,30),
    ([21,35,36,49],2,49,49.01,3.9,7),
])
def test_enumerated_posterior(times,n4,d,s,mc,days):
    args = times,n4,d,s,mc,days
    p = forecast(*args)
    np.testing.assert_allclose(p["candidate"],brute(*args),atol=1e-12,rtol=0)
    old = v547(*args)
    np.testing.assert_allclose(p["v547"],old["candidate"],rtol=0,atol=1e-15)
    np.testing.assert_allclose(p["always_local"],old["always_local"],rtol=0,atol=1e-15)
    assert all(0<=v[1]<=v[0]<=1 for v in p.values())


def test_shape_exposure():
    for k in (-HALF_LOG,0,HALF_LOG):
        for s in (60,80,90,100):
            norm = quad(lambda x: math.exp(k*x),-2,0)[0]/2
            expected = quad(lambda t: math.exp(k*min((t-60)/30,1))/norm,
                            s,s+30,points=[90] if s<90<s+30 else None)[0]
            assert math.isclose(shape_exposure(k,60,s,30),expected,
                                rel_tol=1e-12,abs_tol=1e-12)


def test_gap_and_boundary():
    for t in ([0.], [61.], [float("nan")]):
        with pytest.raises(ValueError):
            forecast(t,0,60,61,3,30)
    with pytest.raises(ValueError):
        forecast([],0,59.9,60,3,30)
    with pytest.raises(ValueError):
        forecast([],0,60,59.9,3,30)
