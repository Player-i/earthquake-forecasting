from datetime import datetime, timedelta, timezone
from hashlib import sha256
import numpy as np
import pandas as pd
import pytest

from . import independent, releases, report


def test_all_scores_and_deadline_shifts():
    s = report.report()
    assert len(s) == independent.audit() == 108
    keys = ["panel","stream","control","side"]
    annual = s[s.deadline=="annual"].set_index(keys)
    for key in ["d1","d28"]:
        v = s[s.deadline==key].set_index(keys)
        np.testing.assert_allclose(v.delta_nats-annual.delta_nats,v.shift_vs_annual,atol=1e-12)
    assert (s.low<=s.high).all()
    assert (s.omitted==0).all()


def test_aggregate_digests():
    for file,digest in [
        ("counts.csv","7f1bb6a3093880d5a7ddea8dc41bf86eddfef413acfac16e7fcf29f5ef8fcc11"),
        ("turnover.csv","7990f579e1674331550e5b6e3a24e2a7bd4e7d14794d070998a559af882bc6bf")]:
        assert sha256((report.DEST/file).read_bytes()).hexdigest()==digest
    path = releases.HERE/"verification.csv"
    assert sha256(path.read_bytes()).hexdigest()=="fd744318eb9b0cc6b903871b87cdd3a643f64ef9d09132b995d21eb935bf51c0"
    rows = pd.read_csv(path)
    elapsed = pd.to_datetime(rows.cutoff,utc=True)-pd.to_datetime(rows.released,utc=True)
    assert len(rows)==186 and (elapsed>timedelta()).all() and (elapsed<=timedelta(hours=36)).all()


def test_strict_deadlines():
    t = datetime(2025,7,1,tzinfo=timezone.utc)
    assert releases.choose([(t,"now"),(t-timedelta(hours=36),"first")],t)[1]=="first"
    with pytest.raises(ValueError,match="Stale"):
        releases.choose([(t,"now"),(t-timedelta(hours=37),"old")],t)


def test_cells_and_magnitude():
    row = b"2025/01/01 23:59:59.9999 eq l 3.0 l 32.0005 -115.0005 3 A 12 4 5\n"
    data = row+b"### Number of rows returned: 1\n"
    assert releases.parse(data,2025)[1]["12"]==("2025-01-02",32001,-115000)
    assert not releases.parse(data.replace(b" 3.0 ",b" 2.94 "),2025)[1]
    with pytest.raises(ValueError,match="footer"):
        releases.parse(row,2025)


def test_quiet_exposure_and_unit_invariance():
    n,q,s = np.array([0,1,3]),np.array([1.,1.5,.3]),np.array([.7,.8,.9])
    d = report.contrast(n,q,s,.95)
    assert d[0] == pytest.approx(.25)
    for x in (.01,1.,86400.):
        diff = (n*np.log(x*s)-s*q) - (n*np.log(x*.95)-.95*q)
        np.testing.assert_allclose(diff,d,atol=1e-12)


@pytest.mark.parametrize("n",[15,46,47])
def test_adjacent_blocks(n):
    ix = report.blocks(n)
    assert ix.shape==(2000,n)
    np.testing.assert_array_equal(ix[:,1::2],(ix[:,:n-1:2]+1)%n)
