"""ComCat downloads for forecast v3 (same site as the study's M4.5+ catalogue) and assignment to the 57 zones.

The study's zone catalogues hold earthquakes of depth <= 70 km whose epicentre (latitude, zone-local
longitude = ((longitude - L0 + 180) mod 360) - 180) lies inside the zone polygon (coordinates are
(latitude, local longitude) pairs, as shapely.contains_xy is called with them).
"""
import io
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def fetch_csv(start, end, minmag, path, retries=3):
    """One query (ISO dates, end exclusive) saved to path; returns the number of rows. Raises on a refusal."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return len(pd.read_csv(path))
    q = dict(format="csv", starttime=start, endtime=end, minmagnitude=minmag, orderby="time-asc")
    url = BASE + "?" + urllib.parse.urlencode(q)
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                data = r.read()
            df = pd.read_csv(io.BytesIO(data)) if data.strip() else pd.DataFrame()
            with open(path, "wb") as fh:
                fh.write(data)
            return len(df)
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            if e.code == 400 and b"limit" in body:
                raise ValueError(f"too many rows for {start}..{end}: {body!r}")
            last = f"HTTP {e.code}: {body!r}"
        except Exception as e:  # network hiccup
            last = repr(e)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"ComCat query failed for {start}..{end}: {last}")


def periods(y0, y1, per_year):
    """(start, end) ISO strings splitting [y0, y1) into per_year parts per year."""
    out = []
    for y in range(y0, y1):
        edges = pd.date_range(f"{y}-01-01", f"{y + 1}-01-01", periods=per_year + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            out.append((a.strftime("%Y-%m-%dT%H:%M:%S"), b.strftime("%Y-%m-%dT%H:%M:%S")))
    return out


def assign_to_zones(df, zones, max_depth=70.0):
    """{zone: rows of df inside it}, with columns as the study's zone catalogues (zone-local longitude)."""
    df = df[(df["type"] == "earthquake") & (df.depth <= max_depth)].copy()
    out = {}
    for z, info in zones.items():
        lon_local = ((df.longitude - info["L0"] + 180) % 360) - 180
        inside = shapely.contains_xy(Polygon(info["coords"]), df.latitude.to_numpy(), lon_local.to_numpy())
        sub = df[inside]
        out[z] = pd.DataFrame(dict(id=sub.id, latitude=sub.latitude, longitude=lon_local[inside], time=sub.time,
                                   magnitude=sub.mag, depth=sub.depth))
    return out
