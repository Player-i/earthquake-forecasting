"""Synthetic checks of eligibility prevents guessing unavailable metadata."""
from types import SimpleNamespace
import pandas as pd
import pytest
from forecast_v552.older import has_hash, match, paired, timing


def test_exclude_missing_m4_and_misaligned_windows():
    w = pd.DataFrame(dict(vid=["a", "a", "b", "b", "c", "c"],
                          kind="issued", label="1 Week",
                          mag=[3.,5.,3.,4.,3.,4.], above_main=False,
                          t0=1, t1=[2,2,2,3,2,2]))
    assert list(paired(w, "1 Week", 4).vid) == ["c"]
    assert list(paired(w, "1 Week", 5).vid) == ["a"]
    with pytest.raises(ValueError):
        paired(pd.concat([w,w]), "1 Week", 4)


def test_reindex_time_is_never_replaced_with_update_time():
    r = SimpleNamespace(source="us", code="a", update_time=100, t0=500_000)
    p = dict(type="oaf", status="UPDATE", source="us", code="a",
             updateTime=100, indexTime=500_001, contents={})
    assert match(r, [p]) == p
    assert match(r, [p,p]) is None
    assert timing(r, p) == "late"
    assert timing(r, {**p, "indexTime":200_001}) == "short_lead"
    assert timing(r, {**p, "indexTime":200_000}) == "ok"
    assert timing(r, {**p, "indexTime":99}) == "unknown"
    assert not has_hash(p, "forecast_data.json")
