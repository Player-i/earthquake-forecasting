import math
import numpy as np
import pandas as pd
import pytest

from forecast_v536.model import forecast, exposure, SCALE, P
from forecast_v536.score import panel


def test_integrals():
    np.testing.assert_allclose(exposure(0, 1)*SCALE, math.log(21))
    for a, b in [(0, 2), (10.02, 17.02)]:
        t = np.linspace(a, b, 100001)
        area = [np.trapezoid((t+.05)**(-p), t) for p in P]
        np.testing.assert_allclose(exposure(a, b), area, rtol=1e-7)


def test_timing_and_gap():
    early = forecast(10, 10.02, 3, [.01,.1], [3,4])
    late = forecast(10, 10.02, 3, [8,9], [3,4])
    np.testing.assert_array_equal(early["nested"], late["nested"])
    assert np.all(early["adaptive"] < late["adaptive"])
    assert np.all(forecast(10, 12, 3, [8,9], [3,4])["adaptive"] < late["adaptive"])
    for p in early.values():
        assert 0 < p[1] < p[0] < 1


def test_auxiliary_and_reporting_cells():
    plain = forecast(2, 2, 3, [1,1], [2.95,3.95])
    aux = forecast(2, 2, 3, [1,1,1], [2.95,3.95,2.45])
    np.testing.assert_array_equal(plain["adaptive"], aux["no_small"])
    assert np.all(aux["adaptive"] > plain["adaptive"])
    q = np.array([1,.3])
    rate = 2 + math.log(41)
    expected = 1 - (rate/(rate+q*math.log(9.05/2.05)))**2.25
    np.testing.assert_allclose(aux["nested"], expected)
    hidden = forecast(2, 2, 3, [1,1,1], [2.95,3.95,2.4499])
    np.testing.assert_array_equal(plain["adaptive"], hidden["adaptive"])


def test_invalid_inputs():
    for t in ([0],[-1],[2.01],[np.nan],[]):
        with pytest.raises(ValueError):
            forecast(2, 2, 3, t, [3])
    with pytest.raises(ValueError):
        forecast(2, 1, 3, [], [])


def test_numerical_stability():
    for n in (0,10000):
        pred = forecast(10, 10.02, 4.6, np.ones(n), np.full(n,3))
        for p in pred.values():
            assert 0 <= p[1] <= p[0] <= 1


def test_paired_groups():
    d = pd.DataFrame(dict(vid=list("abc"), t0=[0,0,0], lat=[0,0,10], lon=0, radius=10,
                          y3=[0,1,1],y4=[0,0,1],small=[0,1,0]))
    for name in ("adaptive", "usgs", "nested", "static", "no_small", "half"):
        d[name+"3"], d[name+"4"] = .5, .25
    rows = list(panel(d, "fixture"))
    assert all(r["groups"] == 2 and r["gain"] == r["high"] == r["low"] == 1 for r in rows)
    assert math.isclose(rows[0]["ceiling"], 32**(1/3))
    with pytest.raises(ValueError):
        list(panel(pd.concat([d,d]), "duplicate"))
