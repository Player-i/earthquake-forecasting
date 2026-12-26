from copy import deepcopy

import pytest

from forecast_v523.labels import WEEK
from forecast_v542.labels import outcomes


def test_exact_week_magnitudes_and_circle():
    t = 1733000000000
    region = (t, 0, 0, 10)
    depths = {"min_depth":0,"max_depth":30}
    def row(key, mag, dt=0, lat=0., z=30):
        return dict(id=key, properties=dict(mag=mag, type="earthquake",time=t+dt),
                    geometry=dict(coordinates=[0,lat,z]))
    data = dict(metadata=dict(status=200, count=6, generated=t+5*WEEK),
                features=[row("a",2.95),row("b",4,WEEK),row("c",4,lat=.2),
                          row("d",4,z=31),row("e",5),row("f",2.94)])
    def calc(x):
        return outcomes(x, depths, region, {"e"})
    assert calc(data)==(1,0)
    data["features"][0] = row("a",3.95,WEEK-1)
    assert calc(data)==(1,1)
    data["features"][0] = row("a",4,-1)
    assert calc(data)==(0,0)
    bad = deepcopy(data)
    bad["features"][0] = row("b",4)
    with pytest.raises(ValueError):
        calc(bad)
    data["metadata"]["generated"] -= 1
    with pytest.raises(ValueError):
        calc(data)
