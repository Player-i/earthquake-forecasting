from types import SimpleNamespace
import pytest

from forecast_v564.study import DAY, fingerprint, outcomes


def payload():
    r=SimpleNamespace(vid="a", t0=10,t1=10+30*DAY,reg_lat=0,reg_lon=0,reg_radius=10,
                      min_depth=-5,max_depth=700,mainshock_aliases='["x"]')
    def event(i,t,m,x=0,z=0):
        return dict(id=i,properties=dict(type="earthquake",time=t,mag=m),
                    geometry=dict(coordinates=[x,0,z]))
    features=[event("x",11,6),event("a",10,2.95,z=-5),event("b",r.t1,4),
              event("c",12,5,z=701),event("d",13,4,x=1)]
    return r,dict(metadata=dict(status=200,count=5,generated=r.t1+28*DAY),features=features)


def test_half_open_report_cells():
    row,p=payload()
    assert outcomes(p,row)==(1,0)
    p["features"][1]["properties"]["mag"]=2.949
    assert outcomes(p,row)==(0,0)
    p["features"][2]["properties"].update(mag=3.95,time=row.t1-1)
    assert outcomes(p,row)==(1,1)


def test_fingerprint():
    row,p=payload()
    pin=fingerprint(p,row)
    p["features"].reverse()
    p["metadata"]["generated"]+=1
    assert pin==fingerprint(p,row)
    p["features"][0]["geometry"]["coordinates"][2]+=1
    assert pin!=fingerprint(p,row)


@pytest.mark.parametrize("key,value",[("generated",58*DAY+9),("count",4),("status",500)])
def test_reject_invalid_response(key,value):
    row,p=payload()
    p["metadata"][key]=value
    with pytest.raises(ValueError,match="immature"):
        fingerprint(p,row)
