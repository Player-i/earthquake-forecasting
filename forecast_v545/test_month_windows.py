"""Synthetic tests only. No access to the research archive."""
import json

import numpy as np
import pandas as pd
import pytest

from forecast_v545 import verify
from forecast_v523.cohort import DAY


def test_exact_overlap_and_transitivity():
    frame = pd.DataFrame(dict(t0=[0,30,55,85,27], t1=[31,60,85,115,57],
                              lat=0.,lon=[179.99,-179.99,179.99,179.99,150.],radius=10.))
    frame[["t0","t1"]] *= DAY
    np.testing.assert_array_equal(verify.groups(frame),[0,0,0,3,4])
    with pytest.raises(ValueError):
        verify.groups(frame.assign(radius=0))


def fixture(tmp_path,monkeypatch,days=30,lag=0,radius=12.,delta=0):
    # Replace pin checks only on files created in this test.
    monkeypatch.setattr(verify,"checked",lambda folder,name:tmp_path/name)
    start = 1609459200000
    end = start+days*DAY
    def time(ms):
        return pd.Timestamp(ms,unit="ms",tz="UTC").isoformat()
    (tmp_path/"catalog_download.json").write_text(json.dumps(dict(started_utc=time(end+28*DAY+lag))))
    meta = pd.DataFrame([dict(vid="m/1",event="m",t0=start,t1=end,update_time=start-1)])
    windows = [dict(vid="m/1",kind="issued",mag=m,above_main=False,label="1 Month",
                    t0=start,t1=end+(delta if m==4 else 0)) for m in [3,4]]
    pd.DataFrame(windows).to_csv(tmp_path/"scored.csv.gz",index=False)
    meta.assign(reg_lat=0.,reg_lon=179.99,reg_radius=10.,min_depth=-5.,max_depth=500.,
                ev_time=start-70*DAY,region_class="['SphRegionCircle']",region_filled=False,
                has_fd=True,ms_id="main",all_ids='["m","alias"]',ms_ids='["main","other"]').to_csv(
                    tmp_path/"versions_qc.csv.gz",index=False)

    def row(eid, ts=start, lon=-179.99, z=2., m=3.95, kind="earthquake"):
        return dict(query_event="m",q_lat=0.,q_lon=179.99,q_radius=radius,
                    id=eid,time=time(ts),type=kind,longitude=lon,latitude=0.,depth=z,mag=m)
    rows = [row("at-start",m=2.95,z=-5),row("last",end-1,z=500),row("next",end),
            row("before",start-1),row("outside",lon=-179.),row("deep",z=501.),
            row("below",m=2.949),row("explosion",kind="explosion"),
            row("m"),row("main"),row("other"),row("alias")]
    catalog = pd.DataFrame(rows)
    catalog.to_csv(tmp_path/"comcat_region_extracts.csv.gz",index=False)
    return meta, catalog


@pytest.mark.parametrize("days",[30,31])
def test_full_month_boundaries_and_quiet(tmp_path,monkeypatch,days):
    meta, cat = fixture(tmp_path,monkeypatch,days)
    assert verify.recount(tmp_path,meta)=={"m/1":(2,1)}
    cat.iloc[2:].to_csv(tmp_path/"comcat_region_extracts.csv.gz",index=False)
    assert verify.recount(tmp_path,meta)=={"m/1":(0,0)}


@pytest.mark.parametrize("bad",[dict(lag=-1),dict(radius=9.),dict(days=29),dict(delta=1)])
def test_coverage_and_clock(tmp_path,monkeypatch,bad):
    meta,_ = fixture(tmp_path,monkeypatch,**bad)
    with pytest.raises(ValueError):
        verify.recount(tmp_path,meta)


def test_fail_closed(tmp_path,monkeypatch):
    meta, cat = fixture(tmp_path,monkeypatch)
    for tab in (cat.assign(query_event="elsewhere"),pd.concat([cat,cat])):
        tab.to_csv(tmp_path/"comcat_region_extracts.csv.gz",index=False)
        with pytest.raises(ValueError):
            verify.recount(tmp_path,meta)
