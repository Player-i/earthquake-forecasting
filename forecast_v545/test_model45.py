import math

import numpy as np
import pytest
from scipy.integrate import quad

from forecast_v545.model import forecast


@pytest.mark.parametrize("times,n4,days", [
    ([],0,30), ([.01,40.,69.9,70],2,30), ([.1,39.,65.],0,31)])
def test_direct_poisson_gamma_integrals(times,n4,days):
    knot = 70-days
    rows = []
    for power, prior in enumerate([.25,.5,.25]):
        def f(t):
            return 1/(t+.05) if t<=knot else (knot+.05)**(power-1)/(t+.05)**power
        h = quad(f,0,70,points=[knot])[0]
        g = quad(f,70.1,70.1+days)[0]
        def evidence(q):
            def integrand(a):
                return math.exp(-a*(2+h+q*g))*a**(len(times)-.75)
            return prior*math.prod(map(f,times))*quad(integrand,0,np.inf,epsabs=1e-12)[0]
        rows.append([evidence(q) for q in (0,1,(n4+.2)/(len(times)+2))])
    out = forecast(times,n4,70,70.1,3,days)
    for first,key in enumerate(["candidate","no_flat"]):
        z,m3,m4 = np.sum(rows[first:],axis=0)
        np.testing.assert_allclose(out[key],1-np.array([m3,m4])/z,rtol=0,atol=1e-9)


def test_late_activity_and_gap():
    def calc(t,s=70):
        return forecast(t,1,70,s,3,30)["candidate"]
    early = calc([.1,1,10])
    np.testing.assert_array_equal(early,calc([1,3,40]))
    assert np.all(early < calc([68,69,70]))
    assert np.all(calc([68,69,70],72)<calc([68,69,70]))


@pytest.mark.parametrize("times,n4", [([0],0),([70.1],0),([math.nan],0),([1],2)])
def test_bad_inputs(times,n4):
    with pytest.raises(ValueError):
        forecast(times,n4,70,70.1,3,30)
