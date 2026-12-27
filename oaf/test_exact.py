"""Synthetic, offline checks of release pairing and as-issued history decoding."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from oaf import exact, panel

T = 1704067200000  # 2024-01-01 UTC
END = T + 2 * panel.DAY
START = END + panel.DAY // 4


@pytest.fixture
def release(tmp_path, monkeypatch):
    issue = dict(id="synthetic", ms_time=T, cat_end=END, creation_time=END,
                 update=END+20, index_time=END+30, t0=START, t1=START+panel.WEEK,
                 age=2., start=2.25, cat_count=6, n3=3, n4=2, n5=1, n6=1, n7=1,
                 lat=0., lon=179.99, depth=4., mag=5.21, reg_lat=0., reg_lon=-179.99,
                 radius=10., min_depth=-5., max_depth=700., mcat=3.5)
    forecast = dict(creationTime=END, model=dict(parameters=dict(Mcat=3.5)),
                    forecast=[dict(timeStart=START, timeEnd=START+panel.WEEK)],
                    observations=[dict(magnitude=k, count=issue[f"n{k}"]) for k in range(3, 8)])
    rows = [dict(time=t, mag=m, lat=.01, lon=179.98, depth=3.) for t, m in
            [(END, 6.95), (T-1, 5.), (T+3, 2.95), (T+2, 8.), (T+10, 2.949), (END-1, 3.95)]]
    region = dict(SphRegionCircle=13001, center=dict(lat=0., lon=-179.99), radius=10.)
    data = dict(creation_time_millis=END+10,
                parameters=dict(aftershock_search_region=region, min_depth=-5., max_depth=700.),
                mainshock=dict(mainshock_time=T, mainshock_lat=0., mainshock_lon=179.99,
                               mainshock_mag=5.214869, mainshock_depth=4.),
                results=dict(catalog_result_avail=True, catalog_eqk_count=len(rows),
                             catalog_start_time=T-100, catalog_end_time=END),
                catalog=dict(ForecastCatalog=45003, aftershock_count=len(rows), aftershock_list=rows))
    folder = tmp_path / str(issue["update"])
    folder.mkdir()
    manifest = tmp_path / "manifest.csv"

    def save():
        digests = {}
        for filename, field, obj in [("forecast", "forecast_sha256", forecast),
                                     ("forecast_data", "data_sha256", data)]:
            raw = json.dumps(obj).encode()
            (folder / f"{filename}.json").write_bytes(raw)
            digests[field] = sha256(raw).hexdigest()
        row = dict(event="synthetic", vid=f"synthetic/{END+20}", update_time=END+20, t0=START,
                   source="us", status="ok", index_time=END+30, **digests)
        pd.DataFrame([row]).to_csv(manifest, index=False)
        monkeypatch.setitem(panel.PINS, "manifest.csv", sha256(manifest.read_bytes()).hexdigest())
        return pd.DataFrame([issue]), tmp_path, manifest

    return issue, forecast, data, save


@pytest.mark.parametrize("version", [45001, 45002, 45003])
def test_exact_history(release, version):
    _, _, data, save = release
    cat = data["catalog"]
    cat["ForecastCatalog"] = version
    if version == 45001:
        rows = cat["aftershock_list"]
        xyz = (2**20 + 100) | ((2**22 + 1799800) << 21) | ((2**14 + 300) << 44)
        mt = [((e["time"] + 2**45) << 15) | (2**14 + round(e["mag"]*1000)) for e in rows]
        data["catalog"] = dict(ForecastCatalog=version, eqk_count=len(rows),
                               lat_lon_depth_list=[xyz]*len(rows), mag_time_list=mt)
    t, x, y, m = exact.load_exact(*save())["synthetic"]
    assert t[0] == 15705  # calendar days from 1981-01-01 to 2024-01-01
    np.testing.assert_allclose((t-t[0])*panel.DAY, [0, 3, 2*panel.DAY-1, 2*panel.DAY], atol=.001, rtol=0)
    np.testing.assert_allclose(x, np.array([-.02, -.03, -.03, -.03])*111.12)
    np.testing.assert_allclose(y, [0, 1.1112, 1.1112, 1.1112])
    np.testing.assert_array_equal(m, [5.21, 3., 4., 7.])


def test_empty_release_still_requires_both_products(release):
    issue, forecast, data, save = release
    for b in forecast["observations"]:
        b["count"] = issue[f"n{b['magnitude']}"] = 0
    issue["cat_count"] = data["results"]["catalog_eqk_count"] = 0
    data["catalog"] = dict(ForecastCatalog=45001, eqk_count=0,
                           lat_lon_depth_list=[0], mag_time_list=[0])
    args = save()
    assert exact.load_exact(*args)["synthetic"][3].tolist() == [5.21]
    (args[1] / str(issue["update"]) / "forecast_data.json").unlink()
    with pytest.raises(FileNotFoundError):
        exact.load_exact(*args)


@pytest.mark.parametrize("name", ["manifest.csv", "forecast.json", "forecast_data.json"])
def test_changed_product_or_manifest_is_rejected(release, name):
    issue, _, _, save = release
    args = save()
    path = args[2] if name == "manifest.csv" else args[1] / str(issue["update"]) / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="archive version|checksum"):
        exact.load_exact(*args)


@pytest.mark.parametrize("change, reason", [
    (lambda r, f, d: r.update(update=END+19), "release"),
    (lambda r, f, d: r.update(n3=2), "Observation"),
    (lambda r, f, d: r.update(age=3.), "Clock"),
    (lambda r, f, d: r.update(radius=15.), "region"),
    (lambda r, f, d: r.update(mag=5.22), "Mainshock"),
    (lambda r, f, d: d.update(creation_time_millis=END+21), "Clock"),
    (lambda r, f, d: f["forecast"][0].update(timeEnd=START+1), "Clock"),
    (lambda r, f, d: f["observations"][2].update(count=0), "Observation"),
    (lambda r, f, d: d["catalog"]["aftershock_list"].pop(), "Short catalog"),
    (lambda r, f, d: d["catalog"]["aftershock_list"][0].update(time=END+1), "off-window"),
    (lambda r, f, d: d["catalog"]["aftershock_list"][0].update(lat=1.), "footprint"),
])
def test_inconsistent_release(release, change, reason):
    issue, forecast, data, save = release
    change(issue, forecast, data)
    with pytest.raises(ValueError, match=reason):
        exact.load_exact(*save())


def test_reject_inexact_packed_values():
    with pytest.raises(ValueError, match="inexact"):
        exact._unpack(2**60, float(2**60))
