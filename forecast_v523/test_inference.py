import numpy as np
import pandas as pd
import pytest

from .inference import WEEK_MS, groups, predictions, summarize


def data():
    return pd.DataFrame([
        dict(vid=str(i), t0=pd.Timestamp(day, tz="UTC").value//10**6, lat=0,
             lon=0, radius=10, threshold=m, p=.5, n=1, d=2., s=3., y=i%2, mcat=3.)
        for i,day in enumerate(["2024-12-01","2025-12-01","2026-01-01","2026-09-30","2026-10-01"])
        for m in [3,4]])


def test_unobserved_gap_and_shapes():
    d = data()
    models = predictions(d)
    a, b = np.log(2.05/.05), np.log(10.05/3.05)
    for i, shape in enumerate([.25,.025]):
        assert models["gamma"][i] == pytest.approx(1-((2+a)/(2+a+b))**(shape+1))
        assert models["constant"][i] == pytest.approx(1-(4/11)**(shape+1))
        assert models["prior"][i] == pytest.approx(1-(2/(2+b))**shape)
    np.testing.assert_allclose(models["blend"], (models["gamma"]+.5)/2)
    np.testing.assert_array_equal(predictions(d.assign(y=0,p=.1))["gamma"], models["gamma"])


def test_chain_crossing_dateline_and_touching_weeks():
    d = data().iloc[:4].copy()
    d["lon"] = [179.8,179.95,-179.9,-179.9]
    d["t0"] = [0,0,0,WEEK_MS]
    assert list(groups(d)) == [0,0,0,3]


def test_scores_and_scope():
    d = data()
    summary = summarize(d)
    assert set(summary.panel)=={"early","test","early_low","test_low"}
    row = summary.query("panel=='test' and model=='gamma' and threshold==3").iloc[0]
    assert row.sequences==row.groups==2 and row.hits==1
    q = predictions(d)["gamma"][0]
    assert row.gain==pytest.approx(2*np.sqrt(q*(1-q)))
    assert row.ceiling==pytest.approx(2.)
    assert row.low==pytest.approx(row.leave_min)
    assert row.high==pytest.approx(row.leave_max)
    assert row.brier_delta==pytest.approx((q-.5)**2)
    assert np.isfinite(summarize(d.assign(p=0)).gain).all()
    with pytest.raises(ValueError):
        summarize(pd.concat([d,d]))
