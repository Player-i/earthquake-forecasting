"""Synthetic cutoff boundaries and optional archived product replay."""
from hashlib import sha256
import os
from pathlib import Path

import pytest

from forecast_v566.cohort import AS_OF, DAY, START, END, HOUR, first, status, screen


def test_first_nominal_release_cannot_be_replaced():
    origin = START-2*DAY-600000
    def row(h):
        return dict(source="us", type="oaf", status="UPDATE",
                    code="a", updateTime=origin+h*HOUR)
    assert first([row(49),row(47),row(46)],origin)==row(47)
    assert first([row(46),row(50)],origin) is None
    late = dict(row(48),updateTime=AS_OF+1)
    assert first([late],AS_OF-2*DAY) is None


def test_original_clocks_and_embargoes():
    def reason(t,lead=300000,delay=0,horizon=30):
        return status(t,t+horizon*DAY,t-2*DAY-600000,t-600000+delay,t-599000,t-lead)
    assert reason(START)=="ok"
    assert reason(START-1)=="prior_calendar"
    assert reason(END-1)=="ok"
    assert reason(END)=="protected_v525"
    assert reason(START,299999)=="late_index"
    assert reason(START,delay=1)=="wrong_window_or_lag"
    assert reason(START,horizon=31)=="wrong_window_or_lag"


@pytest.mark.skipif(not (os.getenv("OAF_ARCHIVE") and os.getenv("OAF_DEC_RAW")),
                    reason="requires original archive and December cache")
def test_discovery_and_original_clocks():
    ledger,m=screen(Path(os.environ["OAF_ARCHIVE"]),Path(os.environ["OAF_DEC_RAW"]).parent)
    assert sha256(ledger.to_csv(index=False).encode()).hexdigest()==(
        "4f1c3c27bbc2fd704b902fe412fe59986f63d0296a8b7f0eb91930bcbd126f76")
    assert len(m)==m.event.nunique()==3
    assert (m.t0-m.index_time).min()==1786878
    assert ((m.t0>=START)&(m.t0<END)&(m.t1-m.t0==30*DAY)).all()
