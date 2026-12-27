from urllib.parse import parse_qs,urlparse
from forecast_v572.run import request_url
from forecast_v571.run import request_url as prior

def test_only_serialization_changes():
    r=dict(t0=1734944400000,t1=1737536400000)
    geo=(47.5779,-128.8494,10,-10,100)
    u=parse_qs(urlparse(request_url(r,geo)).query)
    old=parse_qs(urlparse(prior(r,geo)).query)
    assert u["starttime"]==["2024-12-23T09:00:00"]
    u["starttime"]=[u["starttime"][0]+"Z"]
    u["endtime"]=[u["endtime"][0]+"Z"]
    assert u==old
