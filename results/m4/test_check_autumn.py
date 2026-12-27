"""Synthetic V5.24 cache only. No archive or network access."""
from base64 import b64encode
from hashlib import sha256
import json
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pytest

from results.m4 import check_autumn as replay
from results.m4.check_autumn import DAY, HOUR, WEEK


def save(path, obj):
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def synthetic(cache, i):
    event, alias = f"test{i}", f"alias{i}"
    t = 1790856000000 + i*WEEK
    origin, created = t - 2*DAY - 1000, t - 1000
    folder = cache / "products" / str(t-500)
    folder.mkdir(parents=True)
    bins = [dict(magnitude=m, probability=p) for m, p in [(3, .5), (4, .1)]]
    forecast = dict(creationTime=created, model=dict(parameters=dict(Mcat=3)),
                    forecast=[dict(label="1 Week", timeStart=t, timeEnd=t+WEEK, bins=bins)],
                    observations=[dict(magnitude=m, count=int(m == 3)) for m in range(3, 8)])
    main = dict(mainshock_id_list=[event, alias], mainshock_event_id=event,
                mainshock_lat=0, mainshock_lon=0, mainshock_depth=8, mainshock_mag=5.0049,
                mainshock_time=origin)
    region = dict(SphRegionCircle=1, center=dict(lat=0., lon=0.), radius=10.)
    result = dict(catalog_start_time=origin, catalog_end_time=created,
                  catalog_eqk_count=1, catalog_result_avail=True)
    cat = dict(ForecastCatalog=45003, aftershock_count=1,
               aftershock_list=[dict(time=origin+3, mag=2.95, lat=0, lon=0, depth=0)])
    if i:
        cat = dict(ForecastCatalog=45001, eqk_count=1,
                   lat_lon_depth_list=[(0x4000 << 44) | (0x400000 << 21) | 0x100000],
                   mag_time_list=[((origin+3+0x200000000000) << 15) | (2950+0x4000)])
    data = dict(mainshock=main, catalog=cat, creation_time_millis=created, results=result,
                parameters=dict(aftershock_search_region=region, min_depth=-5, max_depth=700))
    fh = save(folder/"forecast.json", forecast)
    dh = save(folder/"forecast_data.json", data)
    contents = {k: dict(sha256=b64encode(bytes.fromhex(v)).decode()) for k, v in
                [("forecast.json", fh), ("forecast_data.json", dh)]}
    product = dict(source="us", status="UPDATE", code=event, type="oaf", contents=contents,
                   updateTime=t-500, indexTime=t-100)
    props = dict(time=origin, ids=f",{event},{alias},", products=dict(oaf=[product]))
    save(cache/f"{event}.json", dict(id=event, properties=props))
    query = urlencode(dict(format="geojson", starttime=replay.iso(t), endtime=replay.iso(t+WEEK),
                           latitude=0., longitude=0., maxradiuskm=12.2, minmagnitude=2.95,
                           eventtype="earthquake", orderby="time-asc"))
    meta = dict(status=200, generated=t+5*WEEK, count=5,
                url="https://earthquake.usgs.gov/fdsnws/event/1/query?" + query)
    records = [dict(id=key, properties=dict(type="earthquake", time=when, mag=mag),
                    geometry=dict(coordinates=[lon, 0, z])) for key, when, mag, lon, z in [
                        (alias, t, 5, 0, 0), ("end", t+WEEK, 5, 0, 0), ("far", t, 5, 1, 0),
                        ("deep", t, 5, 0, 701), ("hit", t, 2.95+i, 0, -5)]]
    label = dict(type="FeatureCollection", metadata=meta, features=records)
    lh = save(cache/f"{event}.targets", label)
    manifest = dict(event=event, vid=f"{event}/{t-500}", code=event, update_time=t-500,
                    index_time=t-100, t0=t, status="ok", forecast_sha256=fh,
                    data_sha256=dh, labels_sha256=lh)
    issue = dict(id=event, ms_time=origin, t0=t, t1=t+WEEK, update=t-500, index_time=t-100,
                 n3=1, n4=0, n5=0, n6=0, n7=0, cat_end=created, creation_time=created,
                 cat_count=1, reg_lat=0, reg_lon=0, radius=10, min_depth=-5, max_depth=700,
                 lat=0, lon=0, depth=8, mag=5, mcat=3)
    return manifest, issue


@pytest.fixture
def panel(tmp_path, monkeypatch):
    m, x = zip(*(synthetic(tmp_path, i) for i in range(2)))
    rows, issues = list(m), list(x)
    for i in range(9):
        event = f"inactive{i}"
        rows.append(dict(m[0], event=event, vid=event+"/1"))
        issues.append(dict(x[0], id=event, n3=0))
    pred = [dict(id=r["id"], active=r["n3"] > 0, eligible_ms=0, selected3=.6, selected4=.2)
            for r in issues]
    tables = dict(autumn_manifest=pd.DataFrame(rows), autumn_issues=pd.DataFrame(issues),
                  autumn_predictions=pd.DataFrame(pred))
    monkeypatch.setattr(replay.freeze, "verify", lambda: {})
    monkeypatch.setattr(replay.freeze, "read", tables.__getitem__)
    return tables


def test_pair(panel, tmp_path):
    output = tmp_path/"check.csv"
    replay.check(tmp_path, output)
    result = pd.read_csv(output)
    assert result.target.tolist() == ["joint", "M3", "M4"]
    assert (result.n == 2).all() and (result.hits3 == 2).all() and (result.hits4 == 1).all()
    np.testing.assert_allclose(result.gain, [np.sqrt(2), 1.2, np.sqrt(2*.8/.9)])
    with pytest.raises(FileExistsError):
        replay.check(tmp_path, output)


@pytest.mark.parametrize("bad", ["missing", "changed", "immature", "short", "query", "duplicate",
                                 "clock", "geometry", "history", "selection", "product", "aliases"])
def test_fail_closed(panel, tmp_path, bad):
    target = tmp_path/"test1.targets"
    raw = json.loads(target.read_bytes())
    m, x = panel["autumn_manifest"], panel["autumn_issues"]
    if bad == "missing":
        target.rename(tmp_path/"unused")
    elif bad == "changed":
        target.write_bytes(target.read_bytes() + b" ")
    elif bad in ("immature", "short", "query", "duplicate"):
        if bad == "immature":
            raw["metadata"]["generated"] -= 1
        elif bad == "short":
            raw["metadata"]["count"] += 1
        elif bad == "query":
            raw["metadata"]["url"] += "&limit=10"
        else:
            raw["features"][1]["id"] = raw["features"][0]["id"]
        m.loc[1, "labels_sha256"] = save(target, raw)
    elif bad == "clock":
        x.loc[1, "creation_time"] += HOUR
    elif bad == "geometry":
        x.loc[1, "radius"] += 1
    elif bad == "history":
        x.loc[1, "n4"] = 1
    elif bad == "selection":
        panel["autumn_predictions"].loc[1, "active"] = False
    elif bad == "product":
        m.loc[1, "forecast_sha256"] = "0"*64
    else:
        path = tmp_path/"test1.json"
        detail = json.loads(path.read_bytes())
        detail["properties"]["ids"] += "test0,"
        save(path, detail)
    output = tmp_path/"check.csv"
    with pytest.raises(ValueError):
        replay.check(tmp_path, output)
    assert not output.exists()
