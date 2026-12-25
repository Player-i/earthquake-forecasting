from datetime import timedelta
import math

import pandas as pd
import pytest

from forecast_v566.checkpoint import DAY, PRIOR_SEAL, future_table, preflight


def test_protected_month():
    x=dict(event="a",vid="a/1",t0=0,t1=30*DAY,mainshock_aliases='["a"]',
           reg_lat=0.,reg_lon=0.,reg_radius=10.)
    m=pd.DataFrame([x])
    prior=pd.DataFrame([dict(x,event="b",vid="b/2",mainshock_aliases='["b"]',
                             reg_lon=10.,t0=10*DAY,t1=17*DAY)])
    with pytest.raises(ValueError,match="seal"):
        preflight(m,prior,PRIOR_SEAL-timedelta(seconds=1))
    preflight(m,prior,PRIOR_SEAL)
    with pytest.raises(ValueError,match="intersects"):
        preflight(m,prior.assign(reg_lon=.19),PRIOR_SEAL)
    with pytest.raises(ValueError,match="common"):
        preflight(m,prior.assign(mainshock_aliases='["a","b"]'),PRIOR_SEAL)
    with pytest.raises(ValueError,match="missing"):
        preflight(m,prior.iloc[:0],PRIOR_SEAL)


def test_future_score_orientation_synthetic_only():
    rows=[]
    for i in range(3):
        rows.append(dict(event=str(i),vid=str(i),t0=1,t1=1+30*DAY,lat=0,lon=i,radius=5,
                         usgs3=.6,usgs4=.2,candidate3=.5,candidate4=.1,mixture3=.4,
                         mixture4=.3,half3=.55,half4=.15,y3=int(i>0),y4=int(i==2)))
    z=future_table(pd.DataFrame(rows),["candidate","mixture"])
    r=z.query("target=='joint' and model=='candidate' and reference=='usgs'").iloc[0]
    assert r.groups==3
    assert r.gain==pytest.approx(math.pow((.5*.4*.1)/(.4*.4*.2),1/3))
