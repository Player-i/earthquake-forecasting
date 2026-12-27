import pytest
from forecast_v523.labels import WEEK
from forecast_v532.verify import recount


def response(*events):
    return {"features":[dict(id=k,properties=dict(ids=alias,time=t,type="earthquake",mag=m),
                             geometry=dict(coordinates=[lon,0,z]))
                        for k,alias,t,m,lon,z in events]}


FD = dict(parameters=dict(min_depth=0,max_depth=10,aftershock_search_region=dict(
    center=dict(lat=0,lon=180),radius=15)))


def test_alias_dateline_half_open_depth():
    p = response(("a",",a,",10,2.95,-179.9,10),("b",",b,main,",10,4,180,2),
                 ("c","",10+WEEK,5,180,1),("d","",10,3,180,10.01),
                 ("e","",9,3,180,1),("f","",10,2.94,180,1),
                 ("g","",10,4,179,3))
    assert recount(p,FD,10,{"main"})=={"a":2.95}


def test_duplicate_event_fails():
    item = ("a",",a,",10,4,180,1)
    with pytest.raises(ValueError,match="duplicate"):
        recount(response(item,item),FD,10,set())
