import math

import numpy as np
import pytest

from forecast_v545.horizon import controls
from forecast_v545.model import forecast as slope
from forecast_v546.model import forecast


@pytest.mark.parametrize("mc", [2.,3.,3.5,4.7])
def test_component_isolation(mc):
    args = ([.1,.3,95.,111.],1,112.,112.1,mc,30)
    base = controls(*args)["persistent"]
    arms = forecast(*args)
    candidate, both = arms["candidate"], arms["both"]
    np.testing.assert_allclose([candidate[0],both[0]],base[0],atol=1e-14,rtol=0)
    np.testing.assert_array_equal(arms["slope"],slope(*args)["candidate"])
    if mc <= 3:
        np.testing.assert_allclose([candidate[1],both[1]],base[1],atol=1e-14,rtol=0)
    else:
        assert 0 < base[1] < candidate[1] < both[1] < both[0] < 1


@pytest.mark.parametrize("age",[.01,111.9])
def test_single_report_by_direct_integration(age):
    # M3-only report and Mc=3.5. Enumerate both possible assignments.
    d,s,h = 112.,112.1,30.
    ra,rb = 2+math.log(112.05/.05),147.
    a,b = .25/ra/(age+.05),.1/rb
    g = 10.**(-.5)
    u = ra/(ra+(.1+g)/3*math.log((s+h+.05)/(s+.05)))
    v = rb/(rb+2*g/3*h)
    quiet = (a*u**1.25*v**.1+b*u**.25*v**1.1)/(a+b)
    actual = forecast([age],0,d,s,3.5,h)["candidate"][1]
    assert actual == pytest.approx(1-quiet,abs=1e-14)


def test_empty_history_high_mc():
    p = forecast([],0,112.,112.01,4.,31)
    assert p["both"][0] == p["both"][1]
    assert p["candidate"][1] < p["candidate"][0]


def test_cutoff_and_count():
    with pytest.raises(ValueError):
        forecast([112.01],0,112.,112.1,3.,30)
    with pytest.raises(ValueError):
        forecast([],1,112.,112.1,3.,30)
