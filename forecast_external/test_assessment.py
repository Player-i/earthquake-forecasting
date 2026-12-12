"""Numerical checks for the independent assessment stream."""
import numpy as np
import pandas as pd
import pytest

from forecast_external import assessment


def test_replay_fixed_reward_and_reselect_rival():
    b = pd.DataFrame(dict(dataset=["SCEDC_30"] * 2, start=[0., 30.], end=[30., 60.],
                          events=[1, 1], v510=[-1., -2.], v510_assessed=[1., 2.],
                          v510_scale=[1., 1.], regional_exposure=[1., 2.]))
    for key in assessment.transfer.audit.ARMS:
        b[key] = [-8., -5.]
    b["adaptive"] = [-1., -4.]
    b["regional"] = [-6., -2.]
    q = pd.DataFrame(dict(t=[1., 30., 2., 31.], is_target=[True, True, False, False],
                          L=[1.5] * 4))
    multiplier = np.array([1., 1., 2., .5])
    full, nov = assessment.assess(b, q, multiplier, np.zeros(2))
    assert full["best_etas"] == "adaptive"
    assert nov["best_etas"] == "regional"
    assert full["gain"] == pytest.approx(np.exp((5.-3.-.75)/2))
    assert nov["gain"] == pytest.approx(np.exp(.75))
    assert nov["mc_se_nats"] == pytest.approx(.75)
    with pytest.raises(AssertionError):
        assessment.assess(b, q, multiplier, np.ones(2))
