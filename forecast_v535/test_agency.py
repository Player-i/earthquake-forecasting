import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from forecast_v529.model import prepare
from forecast_v535.select import scopes, state_shape
from forecast_v535.replay import summarize


def sample():
    return prepare(pd.DataFrame([
        dict(panel=panel,vid=panel+str(i),days=7,threshold=m,t0=1000000+i,
             lat=34.,lon=-118.,radius=20.,d=2.,s=2.1,n=3 if m==3 else 1,
             mcat=3.5,p=.6 if m==3 else .25,y=int(i>=m-2),
             state=True,box=i!=2)
        for panel in ["early","test"] for i in range(3) for m in (3,4)]))


def test_primary_and_overlapping_windows():
    s = summarize(sample())
    assert len(s)==32 and s.groups.eq(1).all()
    assert s[s.scope=="box"].sequences.eq(2).all()
    assert s[s.scope=="state"].sequences.eq(3).all()
    assert (s.gain<=s.ceiling+1e-10).all()
    row = s.query("model=='standalone' and scope=='state' and panel=='test' and target=='joint'").iloc[0]
    assert row.ceiling==pytest.approx((.4*.35*.25)**(-1/3))
    np.testing.assert_allclose(s.gain,s.low)
    np.testing.assert_allclose(s.gain,s.high)


def test_location_and_boundaries():
    poly = box(-122.,33.,-117.,39.)
    assert scopes(32.3,-115.,poly)==(False,True)
    assert scopes(37.,-122.,poly)==(True,True)
    assert scopes(38.,-120.,poly)==(True,False)
    with pytest.raises(ValueError):
        scopes(np.nan,-120.,poly)


def test_incomplete_pairs_and_scalar_check():
    with pytest.raises(ValueError):
        summarize(sample().iloc[1:])
    d = sample()
    d.loc[0,"nested"] = .95
    with pytest.raises(AssertionError):
        summarize(d)


def test_source_pin(tmp_path):
    path = tmp_path/"states.zip"
    path.write_bytes(b"wrong boundary")
    with pytest.raises(ValueError):
        state_shape(path)
