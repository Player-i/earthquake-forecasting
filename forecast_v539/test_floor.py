"""Synthetic tests for the standalone zero-count floor and comparators."""
import math

import numpy as np
import pytest

from forecast_v538.model import predict
from forecast_v539.model import forecast


@pytest.mark.parametrize("times,n4,mc", [
    ([], 0, 2.5), ([.01, 28.], 1, 3.25), ([22.]*30, 30, 4.8)
])
def test_locked_controls(times, n4, mc):
    args = (times, n4, 28., 28.1, mc)
    result = forecast(*args)
    old = predict(*args)
    for key in ("candidate", "nested", "persistent"):
        p = result[key]
        assert 0 <= p[1] <= p[0] <= 1
        np.testing.assert_array_equal(p, old["floor" if key=="candidate" else key])


def test_empty_history_and_gap():
    f = forecast([], 0, 28., 29., 3.)
    for i, q in enumerate((1., .1)):
        r = 2. + math.log(28.05/.05)
        exposure = math.log(36.05/29.05)
        quiet = (r/(r+q*exposure))**.25
        assert f["nested"][i] == pytest.approx(1-quiet)
        assert f["candidate"][i] == pytest.approx(1-quiet*(63/(63+7*q))**.1)
        assert f["candidate"][i] > f["nested"][i]
    np.testing.assert_allclose(f["candidate"], f["persistent"])


def test_ignores_time_assignment():
    a = forecast([.01,.03], 1, 28., 28., 3.)
    b = forecast([26.,27.], 1, 28., 28., 3.)
    np.testing.assert_array_equal(a["candidate"], b["candidate"])
    assert np.all(a["persistent"] < b["persistent"])


@pytest.mark.parametrize("times,n4,d,s", [
    ([28.01],0,28.,28.1), ([0],0,28.,28.), ([1],2,28.,28.),
    ([np.nan],0,28.,28.), ([],0,28.,27.)
])
def test_rejects_invalid_history(times, n4, d, s):
    with pytest.raises(ValueError):
        forecast(times, n4, d, s, 3.)
