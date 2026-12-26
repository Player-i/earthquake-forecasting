"""Offline tests for the GeoNet loading conventions."""
import pandas as pd
import pytest

from forecast_v533.nz import _events, _reference, load


def test_raw_threshold_and_millisecond_epoch():
    big = pd.DataFrame([dict(Id="a", time="2000-01-02T00:00:00.000Z",
                             latitude=-34, longitude=180, magnitude=4.)])
    small = pd.DataFrame([dict(id="b", time="2000-01-01T00:00:00.000Z",
                               la=-48, lo=164, m=3.999, depth=10.)])
    d = _events(big,small)
    assert d.t.tolist() == [0.,1.]
    assert d.large.tolist() == [False,True]
    assert d.m.tolist() == [3.999,4.]
    with pytest.raises(ValueError,match="duplicated"):
        _events(big,small.assign(id="a"))


def test_stream_alignment():
    ledger = pd.DataFrame(dict(stream=["primary","dense"],start=[0,0],end=[30,30],
                               events=[2,2],regional=[-4.,-4.],late_joint=[-3.,-2.]))
    row = _reference(ledger).iloc[0]
    assert (row.learner,row.second) == (-3.,-2.)
    with pytest.raises(ValueError,match="Mismatched"):
        _reference(ledger.assign(events=[2,3]))


def test_checksum(tmp_path):
    parent = tmp_path/"challenge_transfer"
    parent.mkdir()
    (parent/"geonet.csv").write_bytes(b"invalid")
    with pytest.raises(ValueError,match="Changed GeoNet input"):
        load(tmp_path)
