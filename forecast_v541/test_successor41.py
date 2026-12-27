import math

import numpy as np
import pytest

from forecast_v540.model import forecast as previous
from forecast_v541.model import forecast, inclusion


def test_quiet():
    z = (35/91)**.1
    assert inclusion([], 56) == pytest.approx(z/(1+z))
    arms = forecast([], 0, 56, 56.1, 3.)
    assert np.all(arms["nested"] < arms["candidate"])
    assert np.all(arms["candidate"] < arms["floor"])


@pytest.mark.parametrize("t", [.01, 28., 56.])
def test_one_report_direct_integral(t):
    rate = 2 + math.log(56.05/.05)
    declining = .25/rate/(t+.05)
    background = .1/91
    bf = (35/91)**.1 * (declining+background)/declining
    assert inclusion([t], 56) == pytest.approx(bf/(1+bf))


def test_late_activity_and_controls():
    assert inclusion([55,56],56) > inclusion([.1,.2],56)
    args = ([1.,2.,50.,55.], 1, 56., 57., 3.1)
    out = forecast(*args)
    assert set(out)=={"nested","floor","persistent","pulse","candidate"}
    for key, value in previous(*args).items():
        np.testing.assert_array_equal(out["pulse" if key=="candidate" else key],value)
    assert 0 < out["candidate"][1] < out["candidate"][0] < 1


def test_cutoff():
    with pytest.raises(ValueError):
        forecast([56.1],0,56.,57.,3.)
