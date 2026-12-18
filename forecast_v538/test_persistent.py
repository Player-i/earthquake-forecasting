"""Numerical integration check independent of latent-label enumeration."""
import math

import numpy as np
import pytest
from scipy.special import roots_genlaguerre

from forecast_v538.model import posterior, predict


def evidence(times, d, s, q):
    # Direct two-dimensional quadrature. Absorb the zero-count exposures
    # into the Gamma rates and integrate the remaining polynomial exactly.
    r = 2+math.log((d+.05)/.05)+q*math.log((s+7.05)/(s+.05))
    h = 35+d+7*q
    a, wa = roots_genlaguerre(16,-.75)
    b, wb = roots_genlaguerre(16,-.9)
    values = np.outer(wa,wb)
    for t in times:
        values *= (a[:,None]/r)/(t+.05)+b[None,:]/h
    return values.sum()/r**.25/h**.1


@pytest.mark.parametrize("times,n4,mc", [([],0,3),([.03,18],1,4.5),
                         ([.1,.3,1.,2.,10.,19],0,3.25),([18]*20,7,2.5)])
def test_quadrature(times,n4,mc):
    q = (n4+.1+10.0**np.clip(mc-4,-1,0))/(len(times)+2)
    e = [evidence(times,19,19.03,x) for x in [0,1,q]]
    actual = predict(times,n4,19,19.03,mc)["persistent"]
    np.testing.assert_allclose(actual,1-np.array(e[1:])/e[0],atol=1e-12,rtol=0)


def test_quiet_and_timing():
    quiet = predict([],0,19,19,3)
    np.testing.assert_array_equal(quiet["persistent"],quiet["floor"])
    assert np.all(quiet["persistent"]>quiet["nested"])
    early,late = [predict(t,1,19,19,3) for t in ([.01,.02],[16,18])]
    assert np.all(late["persistent"]>early["persistent"])
    np.testing.assert_array_equal(late["nested"],early["nested"])


def test_cutoff():
    for t in [[0],[-1],[19.01],[np.nan]]:
        with pytest.raises(ValueError):
            predict(t,0,19,19.1,3)
    for n4 in [-1,1,.5]:
        with pytest.raises(ValueError):
            predict([],n4,19,19.1,3)
    with pytest.raises(ValueError):
        predict([],0,19,18,3)


def test_dense_sequence():
    w = posterior(np.linspace(.0001,19,800),19)
    assert np.isfinite(w).all() and np.all(w>=0) and abs(w.sum()-1)<1e-12
