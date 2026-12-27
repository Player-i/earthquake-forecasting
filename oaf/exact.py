"""Read as-issued OAF histories from a complete external V5.23 product cache.

The catalog decoding and observation rules follow forecast_v523/{decoder,replay}
at the revision pinned in panel.MANIFEST. The inputs are the released catalog,
with its original completeness and precision limits. There is no retrospective
catalog supplementation or use of forecast probabilities. As in transfer.history,
retain the mainshock mark, round aftershock marks to tenths and use a local
planar projection. An incompatible footprint aborts the run.
"""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import panel
from .panel import DAY, WEEK

EPOCH = 347155200000  # 1981-01-01 UTC, milliseconds
KM = 111.12


class Shock(NamedTuple):
    time: int
    mag: float
    lat: float
    lon: float
    depth: float


def _unpack(xyz, mt):
    # OpenSHA CompactEqkRupList. Converting to float before decoding can
    # silently shift locations or change threshold membership.
    if any(type(x) is not int or not 0 < x < 1 << 63 for x in (xyz, mt)):
        raise ValueError("Missing or inexact packed integer")
    return Shock(((mt >> 15) & 0x3fffffffffff) - 0x200000000000,
                 ((mt & 0x7fff) - 0x4000) / 1000,
                 ((xyz & 0x1fffff) - 0x100000) / 10000,
                 (((xyz >> 21) & 0x7fffff) - 0x400000) / 10000,
                 (((xyz >> 44) & 0x1ffff) - 0x4000) / 100)


def _catalog(r, data):
    cat, result = data["catalog"], data["results"]
    n = result["catalog_eqk_count"]
    if (type(n) is not int or n < 0 or n != r.cat_count or
            result["catalog_result_avail"] is not True):
        raise ValueError(f"Missing or mismatched catalog for {r.id}")
    version = cat["ForecastCatalog"]
    if version == 45001 and cat["eqk_count"] == n:
        # Packed lists may have unused storage, even for an empty catalog.
        rows = [_unpack(x, m) for x, m in zip(cat["lat_lon_depth_list"][:n],
                                              cat["mag_time_list"][:n], strict=True)]
    elif version in (45002, 45003) and cat["aftershock_count"] == n:
        rows = [Shock(*(item[k] for k in Shock._fields)) for item in cat["aftershock_list"]]
    else:
        raise ValueError(f"Unsupported or mismatched catalog for {r.id}")
    if len(rows) != n:
        raise ValueError(f"Short catalog for {r.id}")
    for e in rows:
        if not (type(e.time) is int and all(math.isfinite(x) for x in e)
                and result["catalog_start_time"] <= e.time <= r.cat_end
                and -90 <= e.lat <= 90 and -360 <= e.lon <= 360):
            raise ValueError(f"Invalid or off-window catalog entry for {r.id}")
    return rows


def _product(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Product checksum mismatch: {path}")
    return json.loads(raw)


def _history(r, release, cache):
    if not (release.vid == f"{r.id}/{r.update}" and release.update_time == r.update
            and r.update <= release.index_time == r.index_time < release.t0 == r.t0
            and r.t0 + WEEK == r.t1):
        raise ValueError(f"Wrong or late release for {r.id}")
    folder = cache / str(r.update)
    forecast = _product(folder / "forecast.json", release.forecast_sha256)
    data = _product(folder / "forecast_data.json", release.data_sha256)
    main, result, params = data["mainshock"], data["results"], data["parameters"]
    windows = [(w["timeStart"], w["timeEnd"]) for w in forecast["forecast"]]
    if not (main["mainshock_time"] == r.ms_time < r.cat_end == result["catalog_end_time"]
            and result["catalog_start_time"] <= r.cat_end <= data["creation_time_millis"] <= r.update
            and r.cat_end <= forecast["creationTime"] == r.creation_time <= r.update
            and DAY <= r.creation_time - r.ms_time <= WEEK
            and windows.count((r.t0, r.t1)) == 1 and r.update <= min(windows)[0]
            and math.isclose(r.age, (r.cat_end - r.ms_time) / DAY, rel_tol=0, abs_tol=1e-12)
            and math.isclose(r.start, (r.t0 - r.ms_time) / DAY, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"Clock mismatch for {r.id}")
    region = params["aftershock_search_region"]
    issued = [main["mainshock_lat"], main["mainshock_lon"], main["mainshock_depth"],
              region["center"]["lat"], region["center"]["lon"],
              region["radius"], params["min_depth"], params["max_depth"],
              forecast["model"]["parameters"]["Mcat"]]
    expected = [r.lat, r.lon, r.depth, r.reg_lat, r.reg_lon, r.radius,
                r.min_depth, r.max_depth, r.mcat]
    # The forecast's magMain is rounded to hundredths, unlike the catalog field.
    if ("SphRegionCircle" not in region or not np.allclose(issued, expected, rtol=0, atol=1e-8)
            or not math.isclose(main["mainshock_mag"], r.mag, rel_tol=0, abs_tol=.005001)):
        raise ValueError(f"Mainshock, region or completeness mismatch for {r.id}")

    # The USGS observation counter excludes the first three milliseconds
    # and uses a half-tenth tolerance at each threshold, including M3.
    rows = [e for e in _catalog(r, data) if e.time >= r.ms_time + 3 and e.mag >= 2.95]
    rows.sort(key=lambda e: e.time)
    obs = sorted((b["magnitude"], b["count"]) for b in forecast["observations"])
    counts = [(k, sum(e.mag >= k - .05 for e in rows)) for k in range(3, 8)]
    if obs != counts or any(getattr(r, f"n{k}") != n for k, n in counts):
        raise ValueError(f"Observation mismatch for {r.id}")

    events = [Shock(r.ms_time, r.mag, r.lat, r.lon, r.depth), *rows]
    time, mag, lat, lon, depth = np.asarray(events).T
    t = time / DAY - EPOCH / DAY
    x = ((lon - r.reg_lon + 180) % 360 - 180) * KM * np.cos(np.radians(r.reg_lat))
    y = (lat - r.reg_lat) * KM
    if (np.any(np.hypot(x, y) > r.radius) or
            np.any((depth < r.min_depth) | (depth > r.max_depth))):
        raise ValueError(f"History outside transfer footprint for {r.id}")
    mag[1:] = np.floor(mag[1:] * 10 + .5) / 10
    return t, x, y, mag


def load_exact(issues, cache, manifest=None):
    """Return id -> (days since 1981, east km, north km, magnitude).

    Each requested issue requires cache/<update_ms>/{forecast,forecast_data}.json.
    A local manifest must match the same pin as the default git object. Missing
    or mismatched products raise even when the published M3+ count is zero.
    """
    raw = (Path(manifest).read_bytes() if manifest is not None else
           subprocess.check_output(["git", "show", panel.MANIFEST], cwd=panel.ROOT))
    m = pd.read_csv(BytesIO(panel.checked("manifest.csv", raw)))
    if not (m.status.eq("ok").all() and m.source.eq("us").all() and m.event.is_unique
            and m.vid.is_unique and m.update_time.is_unique and issues.id.is_unique
            and issues.id.isin(m.event).all()):
        raise ValueError("Missing, ambiguous or invalid release")
    releases = m.set_index("event")
    return {r.id: _history(r, releases.loc[r.id], Path(cache)) for r in issues.itertuples()}
