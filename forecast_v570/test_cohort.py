"""Synthetic edge checks and optional offline metadata replay."""
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from forecast_v570.cohort import CUTOFF, covers, screen


def test_exact_circle_and_magnitude_limit():
    old = (32.,-140.,10.,-5.,700.)
    candidate = SimpleNamespace(reg_lat=32.,reg_lon=-140.,reg_radius=10.,
                                min_depth=-5.,max_depth=700.,min_mag=2.95)
    assert covers(old,candidate)
    for field,x in [("min_depth",-4.99), ("max_depth",699.99), ("min_mag",2.951),
                    ("reg_lat",32.00001), ("reg_radius",9.999999)]:
        changed = vars(candidate).copy()
        changed[field] = x
        assert not covers(old, SimpleNamespace(**changed))


def test_antimeridian_containment():
    old = (0.,179.99,10.,-5.,700.)
    candidate = SimpleNamespace(reg_lat=0.,reg_lon=-179.99,reg_radius=12.23,
                                min_depth=-6.,max_depth=701.,min_mag=2.5)
    assert covers(old,candidate)
    candidate.reg_radius=12.22
    assert not covers(old,candidate)


@pytest.mark.skipif(not all(os.getenv(k) for k in ("OAF_ARCHIVE","OAF_WORK63","OAF_WORK64")),
                    reason="needs pinned archive and original issue caches")
def test_pinned_inventory():
    result=screen(*(Path(os.environ[k]) for k in ("OAF_ARCHIVE","OAF_WORK63","OAF_WORK64")))
    assert sha256(result.to_csv(index=False).encode()).hexdigest()==(
        "9d3128bdd7165989590e3e9c81850336dad2a7cda8baa03e09963085b555ffc3")
    ok=result[result.status=="ok"]
    assert ok.groupby("panel").size().to_dict()=={63:2,64:4}
    assert (ok.index_time<=CUTOFF).all() and (ok.cat_end>=ok.t1).all()
    assert ((ok.cat_end-ok.t1)<=7*86400000).sum()==5


def test_recount_clock_reporting_and_precision():
    from forecast_v523.decoder import Shock
    from forecast_v570.check import classify
    def label(t,m,x=0,z=10):
        return classify([Shock(t,m,x,0,z)],(0,0,10,-5,700),1,5)
    assert label(1,2.949)==label(5,5)==label(2,5,1)==0
    assert label(1,2.95)==label(4,3.949)==1
    assert label(4,3.95)==2
    with pytest.raises(ValueError,match="boundary"):
        label(2,3,10/111.12)
    with pytest.raises(ValueError,match="boundary"):
        label(2,4,z=700)
