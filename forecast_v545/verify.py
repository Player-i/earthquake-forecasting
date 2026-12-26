"""Verify the original USGS month windows with a separate ComCat recount."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import angle, checked


def groups(frame):
    """Connected components of simultaneous intersecting forecast circles."""
    a = frame[["t0", "t1", "lat", "lon", "radius"]].to_numpy(float)
    start, end, lat, lon, rad = a.T
    if (not np.isfinite(a).all() or (start >= end).any() or (rad <= 0).any()
            or (abs(lat) > 90).any() or (abs(lon) > 360).any()):
        raise ValueError("Invalid forecast extent")
    component = np.arange(len(a))
    for i in range(len(a)):
        distance = angle(lat[i], lon[i], lat, lon)*111.12
        shared = (start < end[i]) & (end > start[i]) & (distance <= rad+rad[i])
        ids = np.unique(component[shared])
        component[np.isin(component, ids)] = ids.min()
    return component


def _count(rows, v, start, end):
    if rows is None or rows.empty:
        raise ValueError("Missing ComCat extract")
    box = rows[["q_lat", "q_lon", "q_radius"]].drop_duplicates()
    if len(box) != 1 or not np.isfinite(box.to_numpy()).all():
        raise ValueError("Ambiguous query geometry")
    lat, lon, radius = box.iloc[0]
    # Query radii were rounded to 3 decimals and use a different Earth radius.
    extent = angle(lat, lon, v.reg_lat, v.reg_lon) + v.reg_radius/111.12
    if np.deg2rad(extent)*6371 > round(radius, 3):
        raise ValueError("ComCat query does not contain forecast circle")

    exclude = {v.event, v.ms_id}
    exclude.update(json.loads(v.all_ids))
    if isinstance(v.ms_ids, str):
        exclude.update(json.loads(v.ms_ids))
    active = rows[(rows.ms >= start) & (rows.ms < end)]
    if active.type.isna().any():
        raise ValueError("Missing event type")
    events = active[active.type.eq("earthquake") & ~active.id.isin(exclude)]
    if (events.id.isna().any() or events.id.duplicated().any()
            or not np.isfinite(events[["latitude","longitude","depth","mag"]].to_numpy()).all()):
        raise ValueError("Ambiguous event records")
    distance = angle(v.reg_lat, v.reg_lon, events.latitude, events.longitude)*111.12
    inside = (distance <= v.reg_radius) & events.depth.between(v.min_depth, v.max_depth)
    mags = events.loc[inside, "mag"]
    return int((mags >= 2.95).sum()), int((mags >= 3.95).sum())


def recount(data, meta):
    """Require complete coverage and return raw counts for every locked issue."""
    data = Path(data)
    if (meta.empty or not meta.vid.is_unique or
            meta[["vid","event","t0","t1","update_time"]].isna().any().any()):
        raise ValueError("Missing or duplicate issue")
    info = json.loads(checked(data, "catalog_download.json").read_text())
    cutoff = pd.Timestamp(info["started_utc"]).value//1_000_000 - 28*DAY
    if (meta.t1 > cutoff).any() or not (meta.t1-meta.t0).isin([30*DAY,31*DAY]).all():
        raise ValueError("Immature or invalid month")

    # Validate both issued clocks without consulting archived counts or hits.
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=["vid","kind","label","t0","t1","mag","above_main"])
    w = w[w.vid.isin(meta.vid) & (w.kind=="issued") & (w.label=="1 Month")
          & ~w.above_main & w.mag.isin([3.,4.])]
    expected = meta.set_index("vid")[["t0","t1"]].sort_index()
    for m in (3.,4.):
        subset = w[w.mag==m].set_index("vid")[["t0","t1"]].sort_index()
        if not subset.index.equals(expected.index) or not np.array_equal(subset.values, expected.values):
            raise ValueError("Issued monthly clocks do not match the manifest")

    versions = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False,
                           float_precision="round_trip").set_index("vid",verify_integrity=True)
    catalog = pd.read_csv(checked(data, "comcat_region_extracts.csv.gz"), float_precision="round_trip")
    catalog = catalog[catalog.query_event.isin(meta.event)].copy()
    times = pd.to_datetime(catalog.time,format="ISO8601",utc=True)
    if times.isna().any():
        raise ValueError("Missing catalog time")
    catalog["ms"] = (times-pd.Timestamp("1970-01-01",tz="UTC"))//pd.Timedelta(milliseconds=1)
    extracts = dict(iter(catalog.groupby("query_event")))
    out = {}
    for row in meta.itertuples():
        if row.vid not in versions.index:
            raise ValueError("Unknown release")
        v = versions.loc[row.vid]
        if (v.event != row.event or v.update_time != row.update_time or row.update_time >= row.t0
                or v.region_filled or not v.has_fd or v.region_class != "['SphRegionCircle']"
                or not np.isfinite([v.reg_lat,v.reg_lon,v.reg_radius,v.min_depth,v.max_depth,v.ev_time]).all()
                or v.min_depth > v.max_depth or v.reg_radius <= 0 or row.t0 < v.ev_time - 60*DAY):
            raise ValueError("Unverified issue or insufficient catalog coverage")
        out[row.vid] = _count(extracts.get(row.event), v, row.t0, row.t1)
    return out
