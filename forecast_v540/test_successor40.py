import math

import numpy as np
import pytest

from forecast_v539.model import forecast as prior
from forecast_v540.model import forecast


@pytest.mark.parametrize("times,d", [([],42.), ([1.,35.],42.), ([1.,7.],7.)])
def test_zero_pulse_and_controls(times,d):
    args = (times,0,d,d+.1,3)
    out = forecast(*args)
    old = prior(*args)
    np.testing.assert_array_equal(out["candidate"], out["floor"])
    np.testing.assert_array_equal(out["floor"],old["candidate"])
    for key in ("nested","persistent"):
        np.testing.assert_array_equal(out[key],old[key])


@pytest.mark.parametrize("gap", [0.,.1,7.])
def test_integrated_excess(gap):
    out = forecast([35.,42.],1,42.,42.+gap,3.)
    expected = 2*math.log(42.05/35.05)/math.log(42.05/.05)
    t = np.linspace(gap,gap+7,10001)
    mass = np.trapezoid((1-expected)*2**(-t/7)/14,t)
    observed = (1-out["candidate"])/(1-out["floor"])
    np.testing.assert_allclose(observed,np.exp(-mass*np.array([1.,.3])),atol=1e-9,rtol=0)
    assert np.all(out["candidate"] > out["floor"])
    assert 0 < out["candidate"][1] < out["candidate"][0] < 1


def test_reject_future():
    with pytest.raises(ValueError):
        forecast([42.01],0,42.,42.02,4.)
