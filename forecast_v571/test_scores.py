import math
import numpy as np
import pytest

from forecast_v571.run import compare, request_url

def test_stress_only_upward():
    p=dict(nested=(.2,.05),candidate=(.3,.1),usgs=(.5,.2))
    rows=list(compare([p,p],[1,1],[0,2]))
    z=[r for r in rows if r["candidate"]=="nested" and r["reference"]=="usgs"]
    assert all(r["upward"]==1 for r in z)
    assert z[0]["ratio"]==pytest.approx(.15/.3)
    assert z[1]["ratio"]==pytest.approx(math.sqrt(.15/.3*.05/.2))
    assert z[2]["ratio"]==pytest.approx(z[1]["ratio"]/z[0]["ratio"])

def test_url():
    from urllib.parse import parse_qs,urlparse
    u=parse_qs(urlparse(request_url(dict(t0=0,t1=86400000),(22,36,10,-5,100))).query)
    assert float(u["maxradius"][0])*111.12==pytest.approx(12.2)
    assert "minmagnitude" not in u and "mindepth" not in u
    assert u["includeallorigins"]==u["includeallmagnitudes"]==["true"]

def test_ablation_and_no_zero_substitution():
    p=dict(nested=(.2,.05),candidate=(.3,.1),usgs=(.5,.2))
    r=list(compare([p],[1],[0]))
    assert r[0]["ratio"]==pytest.approx(r[1]["ratio"])
    a=[z for z in r if z["candidate"]=="candidate" and z["reference"]=="nested"]
    assert a[0]["ratio"]==pytest.approx(.2/.15)
    assert a[2]["ratio"]==1
    with pytest.raises(ValueError):
        list(compare([p],[None],[0]))
