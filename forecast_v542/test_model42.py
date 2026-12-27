import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta

from forecast_v541.model import forecast as old
from forecast_v542.model import forecast, beta_nodes


@pytest.mark.parametrize("a,b", [(.2,1.8), (1.1,.9), (7.2,10.8), (.2,2001.8)])
def test_moments(a,b):
    q,w = beta_nodes(a,b)
    assert np.all((0<q)&(q<1)) and np.all(w>=0)
    assert w.sum()==pytest.approx(1.)
    assert w@q==pytest.approx(a/(a+b))
    assert w@(q**2)==pytest.approx(a*(a+1)/((a+b)*(a+b+1)))


@pytest.mark.parametrize("mc", [2.5,3.4,4.7])
def test_empty_catalog_independent_integral(mc):
    r = 2 + math.log(10.05/.05)
    h = math.log(17.15/10.15)/r
    z = (35/45)**.1
    def hit(q):
        return 1 - (1+q*h)**(-.25)*(1+z*(1+q*7/45)**(-.1))/(1+z)
    g = 10.**(min(4.,max(3.,mc))-4)
    a,b = .1+g,1.9-g
    val,_ = quad(hit,0,1,weight="alg",wvar=(a-1,b-1),epsabs=1e-13)
    result = forecast([],0,10,10.1,mc)
    np.testing.assert_allclose(result["candidate"], [hit(1.),val/beta(a,b)],
                               atol=1e-12,rtol=0)


def test_concavity_and_controls():
    args = ([.02,.03,2.,9.9],2,10,10.1,3.8)
    result = forecast(*args)
    for key,value in old(*args).items():
        np.testing.assert_array_equal(value,result["previous" if key=="candidate" else key])
    a,b = result["candidate"]
    assert a==result["previous"][0]
    assert 0 < b < result["previous"][1] <= a


def test_cutoff():
    with pytest.raises(ValueError):
        forecast([10.1],0,10,10.2,3.)
