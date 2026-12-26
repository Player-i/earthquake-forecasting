"""Synthetic histories only. No archive or outcome access."""
import math

import numpy as np
import pytest

from forecast_v543.model import forecast
from forecast_v544.audit import independent


@pytest.mark.parametrize("times,n4,mc", [
    ([],0,2.5), ([.01],1,4.1), ([35.],0,3.), ([.01,12,13,33,34],2,3.67),
    ([34.]*25,25,3.5), (np.geomspace(.0001,35,200),18,4.5),
    (np.linspace(.01,35,400),0,2.95),
])
def test_independent_quadrature(times,n4,mc):
    args = times,n4,35.,35.01,mc
    observed = independent(*args)
    np.testing.assert_allclose(observed,forecast(*args)["candidate"],rtol=0,atol=1e-9)
    assert 0 <= observed[1] <= observed[0] <= 1


def test_zero_history_and_unobserved_gap():
    for start in (35.,37.,45.):
        r = 2 + math.log(701.)
        f = math.log((start+7.05)/(start+.05))
        expected = [1-(r/(r+q*f))**.25 for q in (1.,.1)]
        np.testing.assert_allclose(independent([],0,35.,start,3.),expected,rtol=0,atol=1e-14)


@pytest.mark.parametrize("ages,n4,start", [
    ([35.001],0,35.5),([0],0,35),([1],2,35),([1],.5,35),([],0,34),([np.nan],0,35)
])
def test_bad_inputs(ages,n4,start):
    with pytest.raises(ValueError):
        independent(ages,n4,35,start,3.)
