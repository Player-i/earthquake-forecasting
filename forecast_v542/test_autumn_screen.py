"""No catalog or outcome access."""
from base64 import b64encode

from forecast_v523.labels import WEEK
from forecast_v542.cohort import DAY, select, intersects


def test_temporal_spatial_intersection():
    a = (0, 0., 179.99, 3.)
    assert intersects(a, (WEEK-1, 0., -179.99, 3.))
    assert not intersects(a, (WEEK, 0., -179.99, 3.))
    assert not intersects(a, (0, 0., -170., 3.))


def test_first_issue_no_substitution():
    t = 10*DAY
    file = dict(sha256=b64encode(bytes(32)).decode(), url="https://earthquake.usgs.gov/product/oaf/x")
    obj = dict(source="us", code="sample", type="oaf", status="UPDATE", indexTime=t+3000000,
               contents={"forecast.json":file,"forecast_data.json":file})
    rows = [dict(obj, updateTime=t+100),dict(obj, updateTime=t)]
    assert select(rows, "sample", 0)["update_time"] == str(t)
    assert select(rows, "sample", DAY)["status"] == "no_issue"
