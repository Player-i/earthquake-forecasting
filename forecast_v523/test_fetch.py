"""Offline tests for the historical OAF metadata join."""
from base64 import b64encode

from .fetch import check


def test_require_one_issued_record():
    row = dict(event="us1", vid="us1/100", source="us", code="ci1", update_time="100", t0="200")
    files = {name: dict(url=f"https://earthquake.usgs.gov/product/oaf/ci1/us/100/{name}",
                        sha256=b64encode(bytes(32)).decode())
             for name in ("forecast.json", "forecast_data.json")}
    meta = dict(type="oaf", source="us", code="ci1", updateTime=100, indexTime=120,
                status="UPDATE", contents=files)
    joined = check(row, [meta])
    assert joined["status"] == "ok" and joined["index_time"] == 120
    assert joined["data_sha256"] == joined["forecast_sha256"] == "00" * 32
    assert check(row, None)["status"] == "unavailable"
    assert check(row, [meta, meta])["status"] == "ambiguous"
    for field, value in (("source", "ci"), ("code", "us1"), ("type", "origin"),
                         ("status", "DELETE"), ("updateTime", 101)):
        assert check(row, [dict(meta, **{field:value})])["status"] == "missing"
    for bad in (dict(meta, indexTime=0), dict(meta, contents={}),
                dict(meta, contents=dict(files, **{"forecast.json":dict(files["forecast.json"], sha256="X")}))):
        assert check(row, [bad])["status"] == "incomplete"
