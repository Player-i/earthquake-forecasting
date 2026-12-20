"""Independent small-sample checks. No verification data."""
import numpy as np
import pytest

from forecast_v545.horizon import controls
from forecast_v547.model import forecast
from forecast_v563.study import probabilities


@pytest.mark.parametrize("times,n4,d", [
    ([],0,25), ([.001],0,9), ([.01,1,4,8.1,9],1,9),
    ([.1,2,5,30,49],3,49), ([.1,2,30,59],4,60)])
def test_gauss_jacobi(times,n4,d):
    args=times,n4,d,d+.125,3.4,30
    p=controls(*args)
    np.testing.assert_allclose(probabilities(*args),
        [p[k] for k in ("ungated","persistent","nested")],rtol=0,atol=1e-10)
    if d==60:
        np.testing.assert_allclose(p["ungated"],forecast(*args)["candidate"],rtol=0,atol=1e-12)


def test_gap_and_future():
    args=[.2,1,3],1,4
    assert np.all(controls(*args,4,3,30)["ungated"]>controls(*args,6,3,30)["ungated"])
    with pytest.raises(ValueError):
        controls([4.01],0,4,6,3,30)
