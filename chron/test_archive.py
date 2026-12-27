"""Synthetic checks for the separate, M4-only archive path."""
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

from chron import archive
from m4binary.refresh import SERVICE, utc
from oaf.panel import WEEK

R = SimpleNamespace(id="main", t0=1700000000000, t1=1700000000000+WEEK,
                    reg_lat=0., reg_lon=0., radius=10., min_depth=-5, max_depth=700)
END = R.t1+4*WEEK
AREA = dict(start=R.t0-1000, end=END, lat=0., lon=0., radius=17.)
HEADER = "id,time,updated,type,latitude,longitude,depth,mag\n"


def row(key="event", t=R.t0, kind="earthquake", lat=0, depth=0, mag=3.95):
    return f"{key},{utc(t)},{utc(t)},{kind},{lat},0,{depth},{mag}\n"


def check(extra, count=2):
    return archive.outcome(HEADER + row(key="main") + extra, count, R,
                           {"main", "alias"}, AREA, END)


@pytest.mark.parametrize("changes,y", [
    ({}, 1), (dict(t=R.t0-1), 0), (dict(t=R.t1), 0), (dict(t=R.t1-1), 1),
    (dict(mag=3.949), 0), (dict(key="alias"), 0), (dict(depth=-5), 1),
    (dict(depth=700), 1), (dict(depth=700.01), 0), (dict(depth=-5.01), 0),
    (dict(lat=9.999/111.12), 1), (dict(lat=10.001/111.12), 0)])
def test_boundaries(changes, y):
    content = HEADER + row(key="main", t=R.t0-1000) + row(**changes)
    assert archive.outcome(content, 2, R, {"main", "alias"}, AREA, END) == y


@pytest.mark.parametrize("changes", [
    dict(key="main"), dict(key=""), dict(kind="quarry blast"), dict(mag="nan"),
    dict(depth="inf"), dict(lat=0.2), dict(t=END+1), dict(t=R.t0-1)])
def test_invalid_rows(changes):
    with pytest.raises(ValueError):
        check(row(**changes))


@pytest.mark.parametrize("count", [1, 3, 2., True, 20000])
def test_incomplete(count):
    with pytest.raises(ValueError):
        check(row(), count)


def query(radius=12, end=END, **extra):
    params = dict(latitude=0., longitude=.01, maxradiuskm=radius, minmagnitude=3,
                  eventtype="earthquake", orderby="time-asc", format="csv",
                  starttime=utc(R.t0)[:-1], endtime=utc(end)[:-1], **extra)
    meta = dict(center_lat=0., center_lon=.01, radius_km=radius, min_mag=3,
                catalog_start_ms=R.t0, catalog_end_ms=end, query_url=SERVICE+"?"+urlencode(params))
    return archive.coverage(meta, R, END)


def test_padded_region_and_maturity():
    assert query()["required_km"] == pytest.approx(11.11869, abs=.0001)
    for invalid in [dict(radius=11.1), dict(end=END-1000), dict(end=END+1000), dict(limit=5)]:
        with pytest.raises(ValueError):
            query(**invalid)


@pytest.mark.parametrize("hit,gain,ceiling,brier", [(0, 1.5, 2, .0625), (1, .5, 2, .5625)])
def test_single_case(hit, gain, ceiling, brier):
    result = archive.aggregate("example", .25, .5, hit)
    assert result["gain"] == pytest.approx(gain)
    assert result["ceiling"] == pytest.approx(ceiling)
    assert result["brier"] == brier


def test_bad_manifest(tmp_path):
    (tmp_path / "manifest.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        archive.sources(tmp_path, R)


def test_week_and_observations():
    issue = SimpleNamespace(**vars(R), cat_end=R.t0-1, mag=5, mcat=3,
                            n3=1, n4=0, n5=0, n6=0, n7=0)
    weekly = dict(label="1 Week", timeStart=R.t0, timeEnd=R.t1,
                  bins=[dict(magnitude=4, probability=.05)])
    params = dict(regionType="circle", regionRadius=10, regionCenterLat=0,
                  regionCenterLon=0, magMain=5, Mcat=3)
    obs = [dict(magnitude=m, count=int(m == 3)) for m in range(3, 8)]
    product = dict(creationTime=issue.cat_end, forecast=[weekly],
                   observations=obs, model=dict(parameters=params))
    assert archive.reference(product, issue) == .05
    for obj, field in [(weekly, "timeStart"), (weekly, "timeEnd"), (obs[1], "count"),
                       (params, "regionRadius"), (product, "creationTime")]:
        obj[field] += 1
        with pytest.raises(ValueError):
            archive.reference(product, issue)
        obj[field] -= 1
