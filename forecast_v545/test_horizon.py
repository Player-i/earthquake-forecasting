import numpy as np
import pandas as pd
import pytest

from forecast_v523.cohort import DAY
from forecast_v543.model import forecast
from forecast_v545.horizon import controls
from forecast_v545.study import summarize


@pytest.mark.parametrize("times,n4", [([],0),([.1,.5,1.,46.,48.],2),([58.]*22,1)])
def test_exact_horizon(times,n4):
    args = (times,n4,70.,70.02,3.6)
    base = forecast(*args)
    weeks = controls(*args,7)
    months = controls(*args,30)
    longer = controls(*args,31)
    for k,ref in (("gate","candidate"),("persistent","persistent"),
                  ("ungated","previous"),("nested","nested")):
        np.testing.assert_allclose(weeks[k],base[ref],atol=1e-13,rtol=0)
        assert np.all(weeks[k]<months[k]) and np.all(months[k]<longer[k])


def test_pairing_uses_entire_month():
    frame = pd.DataFrame(dict(vid=["one","two","three"], t0=np.array([0,20,51])*DAY,
                              t1=np.array([30,51,81])*DAY,lat=0.,lon=0.,radius=10.,
                              y3=[0,1,1],y4=[0,0,1]))
    for k in ("candidate","usgs","nested"):
        frame[k+"3"], frame[k+"4"] = .6, .2
    out = list(summarize(frame,["usgs","nested"],"all"))
    assert all(r["gain"]==1 and r["groups"]==2 and r["active_nats"]==0 for r in out)
    with pytest.raises(ValueError):
        list(summarize(pd.concat([frame,frame]),["usgs"],"bad"))
