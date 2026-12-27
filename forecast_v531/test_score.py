"""Synthetic inputs only."""
import numpy as np
import pandas as pd
import pytest

from forecast_v529.model import prepare
from forecast_v530.joint import summarize as original
from forecast_v531.score import scalar_gain, summarize


def sample():
    return prepare(pd.DataFrame([
        dict(panel="all", vid=i, days=7, threshold=m, t0=10**12+i*100,
             lat=0., lon=0., radius=10., lag=age, d=age-.1, s=age+.1,
             n=(i+1 if m==3 else i//2), mcat=2.8+i*.7,
             p=(.6 if m==3 else .2), y=int(i>=m-2))
        for i, age in enumerate([8., 28., 180.]) for m in [3, 4]
    ]))


def test_gains_ceilings_and_strata():
    d = sample().iloc[::-1]
    s = summarize(d)
    assert len(s) == 30
    assert s.groups.eq(1).all()
    assert s.groupby("stratum").sequences.first().to_dict() == {"all":3,"le28":2,"gt28":1}
    assert set(s[s.target=="joint"].model) == {"blend", "nested"}
    np.testing.assert_allclose(s.gain, s.low)
    np.testing.assert_allclose(s.gain, s.high)
    r = s.query("stratum=='all' and model=='blend'").set_index("target")
    assert r.loc["joint", "ceiling"] == pytest.approx((.4*.4*.2)**(-1/3))
    assert r.loc["joint", "gain"] == pytest.approx(scalar_gain(d))
    ref = original(d).query("reference=='usgs'").set_index("target")
    np.testing.assert_allclose(r.gain, ref.gain.loc[r.index])


def test_one_stratum_and_probability_floor():
    d = sample().iloc[:4].copy()
    d["p"] = 0.
    s = summarize(d)
    assert set(s.stratum) == {"all", "le28"}
    assert np.isfinite(s.gain).all()
    assert (s.gain <= s.ceiling).all()


def test_reject_invalid_inputs():
    for key, value in [("lag", 7.), ("lag", 181.), ("p", .99), ("y", 1),
                       ("panel", "other"), ("component", 8)]:
        d = sample()
        d.loc[1, key] = value
        with pytest.raises(ValueError):
            summarize(d)
    with pytest.raises(ValueError):
        summarize(sample().iloc[1:])


def test_scalar_check_detects_changed_model():
    d = sample()
    d.loc[0, "nested"] = .95
    with pytest.raises(ValueError, match="scalar"):
        summarize(d)
