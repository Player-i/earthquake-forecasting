import math
import numpy as np
import pytest

from forecast_v541.model import forecast as ungated
from forecast_v543.model import gate, forecast


@pytest.mark.parametrize("times", [[], [.001]])
def test_no_positive_evidence(times):
    assert gate(times, 2.) == 0.
    out = forecast(times, 0, 2., 2.01, 3.)
    np.testing.assert_array_equal(out["candidate"], out["nested"])


@pytest.mark.parametrize("t", [.01, .3, 1., 2.])
def test_single_report_marginal(t):
    # Direct integral of the one-report likelihood under both rate models.
    declining = .25/((2 + math.log(2.05/.05))*(t+.05))
    bf = (35/37)**.1 * (1 + .1/37/declining)
    assert gate([t], 2.) == pytest.approx(max(0., (bf-1)/(bf+1)))


def test_shared_weight_and_ablations():
    args = ([1.7,1.8,1.9,2.], 1, 2., 2.03, 3.5)
    old = ungated(*args)
    new = forecast(*args)
    assert set(new) == {"candidate","nested","persistent","previous"}
    for k in ("nested","persistent","previous"):
        np.testing.assert_array_equal(new[k],old["candidate" if k=="previous" else k])
    w = gate(args[0], args[2])
    assert 0 < w < 1
    np.testing.assert_allclose(new["candidate"], (1-w)*old["nested"]+w*old["persistent"])
    assert 0 <= new["candidate"][1] <= new["candidate"][0] <= 1


def test_clock_and_marks():
    with pytest.raises(ValueError):
        forecast([2.001],0,2.,2.02,3.)
    with pytest.raises(ValueError):
        forecast([.1],0,2.,1.99,3.)
    with pytest.raises(ValueError):
        forecast([.1],2,2.,2.01,3.)
