"""Metadata-only eligibility, separation and pinned screen regression."""
from hashlib import sha256
import os
from pathlib import Path

import pandas as pd
import pytest

from forecast_v563.cohort import COLS, DAY, START, eligible, metadata, screen, _select


def row(start=START, age=25):
    update=start-300_000
    return dict(vid="v", event="seq", source="us", has_fd=True,
                region_filled=False, model_name="Reasenberg-Jones",
                region_class="['SphRegionCircle']", reg_lat=42., reg_lon=170.,
                reg_radius=30., t0=start, t1=start+30*DAY,
                ms_time=update-age*DAY, cat_end=update,
                creation_time=update, update_time=update, ms_id="alias",
                all_ids=None, ms_ids=None)


def test_history_and_clock_boundaries():
    ok=row()
    sample=[ok, row(age=0), row(age=60), row(age=59.5),
            dict(ok, update_time=ok["update_time"]+1),
            dict(ok, cat_end=ok["creation_time"]+1),
            dict(ok, t1=ok["t1"]+1), dict(ok, event="etas")]
    assert eligible(pd.DataFrame(sample), {"etas"}).tolist()==[
        True,False,False,True,False,False,False,False]


def test_embargoes():
    dec=pd.Timestamp("2025-12-01").value//10**6
    spring=pd.Timestamp("2026-03-01").value//10**6
    at_cap=dict(row(spring), reg_lat=34.5, reg_lon=-118.)
    d=pd.DataFrame([row(dec-30*DAY),row(dec-30*DAY+1),row(spring),at_cap])
    assert eligible(d,set()).tolist()==[True,False,True,False]


def test_reservations_and_aliases():
    a=row()
    b=dict(row(START+60*DAY),vid="b",event="other",ms_id="alias")
    picks=pd.DataFrame([a,b])
    occupied=pd.DataFrame([row(START-30*DAY)])[COLS]
    assert _select(picks,occupied,True).vid.tolist()==["v"]
    occupied["t1"]+=1
    assert _select(picks,occupied,True).vid.tolist()==["b"]


def test_drift_rejected(tmp_path):
    f=tmp_path/"manifest.csv"
    f.write_text("event,t0,t1,other\nexample,1,2,ignore\n")
    digest=sha256(f.read_bytes()).hexdigest()
    assert list(metadata(f,digest))==["event","t0","t1"]
    f.write_text("event,t0,t1\nchanged,1,2\n")
    with pytest.raises(ValueError,match="Changed source"):
        metadata(f,digest)


@pytest.mark.skipif(not os.getenv("OAF_ARCHIVE"),reason="needs pinned OAF archive")
def test_pinned_metadata_screen():
    d=screen(Path(os.environ["OAF_ARCHIVE"]))
    assert d.event.nunique()==len(d)==5
    assert sha256(d.to_csv(index=False).encode()).hexdigest()==(
        "a4eed1291eaa8ccaa394a17a3e2ac483c0b222ab9b95615905f62e8e538ae1ac")
