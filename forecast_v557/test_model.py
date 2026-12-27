"""Synthetic tests of exact transfer and prespecified secondary model."""
import numpy as np
import pandas as pd
import pytest

from forecast_v545.horizon import controls
from forecast_v547.audit import probabilities
from forecast_v547.model import forecast as monthly
from forecast_v556.model import forecast as productivity
from forecast_v557.model import forecast
from forecast_v557.study import summarize_cases

@pytest.mark.parametrize("args", [
    ([], 0, 60., 60.1, 3., 30),
    ([.1, 50., 59., 60.], 2, 60., 60.5, 3.2, 30),
    ([1., 13., 40., 90., 100.], 1, 110., 110.01, 3.5, 30),
    ([1., 4., 50., 280.], 0, 315., 315.1, 2.8, 30),
])
def test_frozen_monthly_prediction(args):
    out = forecast(*args)
    base = monthly(*args)
    regime = productivity(*args)
    for key in base:
        np.testing.assert_array_equal(out[key], base[key])
    np.testing.assert_array_equal(out["v556"], regime["candidate"])
    np.testing.assert_allclose(probabilities(*args),
                               [out["candidate"],out["always_local"],controls(*args)["nested"]],
                               atol=1e-9,rtol=0)
    assert all(np.isfinite(p).all() and 0<=p[1]<=p[0]<=1 for p in out.values())


def test_wrong_horizon():
    with pytest.raises(ValueError):
        forecast([],0,60.,60.1,3.,7)


def test_assessment_and_prestart_denominators():
    d = pd.DataFrame(dict(vid=["a","b"],event=["a","b"],t0=[0,1],t1=[1,2],
                          lat=[0.,10.],lon=[0.,10.],radius=[1.,1.],y3=[0,1],y4=[0,1],
                          candidate3=[.2,.3],candidate4=[.02,.05],
                          usgs3=[.3,.2],usgs4=[.03,.01],
                          nested3=[.25,.3],nested4=[.025,.04],
                          half3=[.275,.25],half4=[.0275,.025]))
    scores = summarize_cases(d,pd.Series(["ok","short_lead"]),["candidate","nested"])
    assert set(scores.query("panel=='all'").decisions)=={1}
    assert set(scores.query("panel=='prestart'").decisions)=={2}
    assert set(scores.query("panel=='all'").m4_hits)=={0}
    assert set(scores.query("panel=='prestart'").m4_hits)=={1}
