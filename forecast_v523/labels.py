"""Verify aftershock labels against the independent November 2026 ComCat extract."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

WEEK = 604800000
PINS = {
    "catalog_download.json": "62d2569775098b46f1a5cffd5dcf2640eda1c3e8d2f9e5778aea52bd6985f90d",
    "comcat_region_extracts.csv.gz": "ea3e5b8e78f28d2464a97d99a11943056b755f27f40dda96a3e384b8fac64e5c",
    "versions_qc.csv.gz": "af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65",
    "scored.csv.gz": "4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e",
}


def checked(folder, name):
    path = Path(folder) / name
    if sha256(path.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f"Wrong data vintage for {name}")
    return path


def angle(lat, lon, lat2, lon2):
    """Central angle in degrees, including across the antimeridian."""
    a, b = np.radians(lat), np.radians(lat2)
    half = np.sin((a-b)/2)**2 + np.cos(a)*np.cos(b)*np.sin(np.radians(lon-lon2)/2)**2
    return np.degrees(2*np.arcsin(np.sqrt(np.clip(half, 0., 1.))))


def count_window(rows, v, t0):
    """Return None if the archived spatial query cannot cover the full OAF circle."""
    if rows is None or rows.empty:
        return None
    bounds = rows[["q_lat", "q_lon", "q_radius"]].drop_duplicates()
    if len(bounds) != 1 or not np.isfinite(bounds.to_numpy()).all():
        return None
    lat, lon, radius = bounds.iloc[0]
    # The ComCat request rounded maxradiuskm to three decimals. Account for
    # slightly different km per degree used by the catalog and OAF circle.
    separation = angle(lat, lon, v.reg_lat, v.reg_lon)
    if (separation + v.reg_radius/111.12) * np.pi * 6371/180 > round(radius, 3):
        return None
    excluded = set(json.loads(v.all_ids)) | {v.event, v.ms_id}
    if isinstance(v.ms_ids, str):
        excluded.update(json.loads(v.ms_ids))
    use = rows[(rows.type == "earthquake") & ~rows.id.isin(excluded) &
               (rows.ms >= t0) & (rows.ms < t0 + WEEK)]
    if (use.id.duplicated().any() or use.id.isna().any() or
            not np.isfinite(use[["latitude", "longitude", "depth", "mag"]].to_numpy()).all()):
        raise ValueError("Ambiguous event records")
    inside = angle(v.reg_lat, v.reg_lon, use.latitude, use.longitude)*111.12 <= v.reg_radius
    mags = use.loc[inside & use.depth.between(v.min_depth, v.max_depth), "mag"]
    return int((mags >= 2.95).sum()), int((mags >= 3.95).sum())


def counts(folder: Path, cohort: pd.DataFrame) -> dict:
    """Reconstruct both labels. Never assign a zero to a missing query."""
    meta = json.loads(checked(folder, "catalog_download.json").read_text())
    cutoff = pd.Timestamp(meta["started_utc"]).value // 1000000 - 4*WEEK
    versions = pd.read_csv(checked(folder, "versions_qc.csv.gz"), low_memory=False,
                           float_precision="round_trip").set_index("vid", verify_integrity=True)
    catalog = pd.read_csv(checked(folder, "comcat_region_extracts.csv.gz"),
                          float_precision="round_trip")
    times = pd.to_datetime(catalog.time, format="ISO8601", utc=True)
    if times.isna().any() or cohort.vid.duplicated().any():
        raise ValueError("Invalid times or repeated version")
    catalog["ms"] = (times - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)
    groups = dict(iter(catalog.groupby("query_event")))
    result = {}
    for r in cohort.itertuples():
        if r.vid not in versions.index or r.t0 + WEEK > cutoff:
            continue
        v = versions.loc[r.vid]
        if (v.event != r.event or v.update_time != r.update_time or v.region_filled or
                v.region_class != "['SphRegionCircle']" or not v.has_fd or
                not np.isfinite([v.reg_lat, v.reg_lon, v.reg_radius, v.min_depth, v.max_depth,
                                 v.ev_time]).all() or v.min_depth > v.max_depth or
                not v.reg_radius > 0 or r.t0 < v.ev_time - 60*86400000):
            continue
        pair = count_window(groups.get(r.event), v, r.t0)
        if pair is not None:
            result[r.vid] = pair
    return result


def crosscheck(folder: Path, cohort: pd.DataFrame, observed: dict) -> dict:
    """Report any uncovered, incomplete, ambiguous or disagreeing reference labels."""
    fields = ["vid","kind","label","t0","t1","mag","above_main","N","complete"]
    source = pd.read_csv(checked(folder, "scored.csv.gz"), usecols=fields)
    ref = source[(source.kind == "issued") & (source.label == "1 Week") &
                 source.mag.isin([3.,4.]) & ~source.above_main & source.complete]
    groups = dict(iter(ref.groupby("vid")))
    problems = {}
    for r in cohort.itertuples():
        if r.vid not in observed:
            problems[r.vid] = "Missing or uncovered catalog"
            continue
        rows = groups.get(r.vid)
        if (rows is None or sorted(rows.mag) != [3.,4.] or
                not (rows.t0 == r.t0).all() or not (rows.t1 == r.t0+WEEK).all()):
            problems[r.vid] = "Missing, incomplete or unmatched reference window"
            continue
        pair = tuple(rows.sort_values("mag").N)
        if observed[r.vid] != pair:
            problems[r.vid] = f"Rebuilt {observed[r.vid]} vs archived {pair}"
    return problems
