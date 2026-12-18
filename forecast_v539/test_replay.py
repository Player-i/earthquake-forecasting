from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_v523.cohort import DAY
from forecast_v539.cohort import separate
from forecast_v539.replay import adjusted, attach, decision, summarize


def test_contact_and_cross_dateline():
    earlier = pd.DataFrame([dict(t0=DAY, reg_lat=0., reg_lon=179.99, reg_radius=10.)])
    def eligible(t):
        return separate(SimpleNamespace(t0=t,t1=t+7*DAY,reg_lat=0.,reg_lon=-179.99,
                                        reg_radius=10.),earlier)
    assert eligible(8*DAY)
    assert not eligible(8*DAY-1)
    assert eligible(-6*DAY)


def test_multiplicity_and_advance():
    base = pd.DataFrame(dict(vid=list("abc"),lat=[1.,1.,1.],lon=0.,radius=10.,
                             t0=[0,0,14*DAY], y3=[0,1,1], y4=[0,0,1]))
    for name in ("adaptive","half","usgs","persistent","nested","candidate"):
        base[name+"3"], base[name+"4"] = .6,.2
    table = pd.DataFrame(summarize(base, "all"))
    assert decision(table)==(False,False)
    assert table.groups.eq(2).all()
    base["candidate3"] = [.001,.999,.999]
    base["candidate4"] = [.0005,.001,.998]
    s = pd.DataFrame(summarize(base,"all"))
    assert decision(s)==(True,True)
    assert (s.adjusted_low<=s.low).all() and (s.adjusted_high>=s.high).all()
    s.loc[s.target=="M4","m4_hits"]=0
    assert decision(s)==(False,False)


def test_group_weights():
    a,b = adjusted(np.array([1.,1.,-2.]),np.array([0,0,1]))
    np.testing.assert_allclose([a,b],np.exp([-2,1]))


def test_invalid_estimates():
    row = dict(candidate=[.3,.4],persistent=[.6,.2],nested=[.4,.1])
    with pytest.raises(ValueError):
        attach(pd.DataFrame(dict(vid=["a"])), [row])
