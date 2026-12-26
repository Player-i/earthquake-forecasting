import pandas as pd
import pytest

from forecast_v550.check import clocks
from forecast_v550.cohort import EVENT, FIELDS, paired


def test_no_inferred_m4_or_clock_alignment():
    d = pd.DataFrame(dict(vid=["a","a","b","b","c","c"],kind="issued",label="1 Month",
                          mag=[3,5,3,4,3,4],above_main=False,t0=9,t1=[15,15,15,16,15,15]))
    assert list(paired(d).vid)==["c"]


def test_index_required_even_with_two_hashes():
    meta = pd.DataFrame(dict(event=EVENT,vid=["a","b"],source="us",code=EVENT,
                             update_time=100,t0=310000,index_time=[10000,10001],
                             forecast_url="",data_url="",status="ok",
                             forecast_sha256="0"*64,data_sha256="1"*64))
    picks = meta[FIELDS].assign(t1=310000+30*86400000,age=336)
    assert list(clocks(picks,meta).status)==["ok","short_lead"]
    with pytest.raises(ValueError):
        clocks(picks,meta.assign(status="unavailable"))
    with pytest.raises(ValueError):
        clocks(picks,meta.assign(index_time=0))
