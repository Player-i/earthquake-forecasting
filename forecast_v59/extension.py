"""Extend recovered EarthquakeNPP SCEDC histories with six annual catalogs.

The original arrays through 2019 and the original fit configuration remain
unchanged. Each new origin year uses the SHA-256-checked SCEDC local-earthquake
catalog from the following January 31 UTC, as pinned in V5.4 releases.csv.
These are revised records assumed available at origin time in the hindcast.
They cannot reconstruct what was published in real time.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from forecast_v52.catalog import order_ties
from forecast_v54 import archive


_START = pd.Timestamp("2020-01-01")
_END = pd.Timestamp("2026-01-01")
_ARRAYS = ("t", "time", "la", "lo", "m")


def _annual(folder):
    rows = archive._manifest("releases.csv")
    archive._check(archive._manifest("background.csv"), rows)
    # _check verifies every issue for the same year names the same revision.
    annual = {int(r["issue"][:4]): r for r in rows}
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    frames = []
    for year in range(_START.year, _END.year):
        r = annual[year]
        frames.append(archive._catalog(folder, year, r["revision"], r["revision_sha256"]))
    reports = pd.concat(frames, ignore_index=True)
    if not reports.eid.is_unique:
        raise ValueError("Repeated event ID across annual SCEDC releases")
    return reports


def extend(data, folder):
    """Return a fresh data dictionary with 2020–25 as the sole test interval.

    Supply the recovered, tie-ordered V5.4 data and the SCEDC archive cache.
    Times use the existing auxiliary epoch in UTC days. Keep cfg, par, scores
    and training boundaries as historical metadata. Only the five event arrays,
    test_idx, T_test and T_end change. No model parameters are estimated here.
    """
    if data["name"] not in ("SCEDC_20", "SCEDC_25", "SCEDC_30"):
        raise ValueError("Expected a Southern California SCEDC benchmark task")
    aux = pd.Timestamp(data["aux"])
    start = (_START - aux) / archive.DAY
    end = (_END - aux) / archive.DAY
    if data["T_end"] != start:
        raise ValueError("History must end at 2020-01-01 UTC")
    n = len(data["t"])
    if (any(len(data[k]) != n for k in _ARRAYS) or not np.isfinite(data["t"]).all()
            or (np.diff(data["t"]) < 0).any() or (data["t"] >= start).any()
            or (data["time"] >= _START.to_datetime64()).any()):
        raise ValueError("Invalid or overlapping SCEDC history")

    reports = _annual(folder)
    # The upstream SCEDC CSV starts at raw M2.00. Enforce that floor before
    # rounding so M1.95–1.99 cannot enter SCEDC_20. The higher cutoffs then
    # admit M2.45 and M2.95 respectively, following npp.load.
    reports = reports.loc[reports.mag >= 2.]
    # V5.2 uses millisecond timestamps. Remove the timezone only after
    # converting to UTC, matching npp.load's timezone-naive UTC epoch.
    time = reports.origin.dt.tz_convert(None).dt.round("ms")
    lat, lon = reports.lat.to_numpy(float), reports.lon.to_numpy(float)
    # Preserve npp.load's floating point half-step rule before thresholding.
    # Test polygon intersections in (latitude, longitude), including edges.
    dm = float(data["cfg"]["delta_m"])
    mag = np.floor(reports.mag.to_numpy(float) / dm + .5) * dm
    keep = (((time >= _START) & (time < _END)).to_numpy()
            & shapely.intersects_xy(data["poly"], lat, lon) & (mag >= data["mc"]))
    time = time[keep]
    added = order_ties(dict(t=((time - aux) / archive.DAY).to_numpy(),
                            time=time.to_numpy(), la=lat[keep], lo=lon[keep], m=mag[keep]))
    arrays = {k: np.concatenate((data[k], added[k])) for k in _ARRAYS}
    return dict(data, **arrays, T_test=start, T_end=end,
                test_idx=np.arange(n, len(arrays["t"]), dtype=np.intp))
