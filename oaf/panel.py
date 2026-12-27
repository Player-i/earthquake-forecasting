"""Rebuild weekly OAF issues, issued controls and independent ComCat labels.

Use the V5.23 release manifest and the public archive's November 2026 extract.
The issue table is constructed without opening either verification table.
All absolute times are epoch ms, age and start are days since the mainshock,
lead is seconds from product update to forecast start, distances are km.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "036ca0b552a45c4dedbe0774b14c1ec6b448d29f:results/v5.23/manifest.csv"
DAY = 86_400_000
WEEK = 7 * DAY
PINS = {
    "manifest.csv": "9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60",
    "versions_qc.csv.gz": "af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65",
    "version_params.csv.gz": "39643ef67eb53696e8cf7d262a3f4322f973ef4bf133940af95ce8cdaf6ca9be",
    "catalog_download.json": "62d2569775098b46f1a5cffd5dcf2640eda1c3e8d2f9e5778aea52bd6985f90d",
    "comcat_region_extracts.csv.gz": "ea3e5b8e78f28d2464a97d99a11943056b755f27f40dda96a3e384b8fac64e5c",
    "scored.csv.gz": "4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e",
}


def checked(name, content):
    if sha256(content).hexdigest() != PINS[name]:
        raise ValueError(f"Wrong archive version or corrupt file: {name}")
    return content


def table(data, name, columns):
    content = checked(name, (data / name).read_bytes())
    return pd.read_csv(BytesIO(content), compression="gzip", usecols=columns,
                       low_memory=False, float_precision="round_trip")


def releases(data, manifest=None):
    """Join by release identity, excluding retrospective event metadata."""
    raw = (manifest.read_bytes() if manifest is not None else
           subprocess.check_output(["git", "show", MANIFEST], cwd=ROOT))
    m = pd.read_csv(BytesIO(checked("manifest.csv", raw)))
    if not (m.status.eq("ok").all() and m.event.is_unique and m.vid.is_unique
            and m.source.eq("us").all() and (m.update_time <= m.index_time).all()
            and (m.index_time < m.t0).all()):
        raise ValueError("Invalid or late release")
    dates = pd.to_datetime(m.t0, unit="ms", utc=True)
    m["split"] = np.select(
        [(dates >= "2024-12-01") & (dates < "2025-12-01"),
         (dates >= "2026-01-01") & (dates < "2026-10-01")],
        ["dev", "test"], default="embargo")
    keys = ["vid", "event", "source", "code", "update_time"]
    fields = [
        "creation_time", "ms_time", "cat_end", "magMain", "obs", "cat_count",
        "cat_maxmag", "ms_lat", "ms_lon", "ms_depth", "reg_lat", "reg_lon",
        "reg_radius", "min_depth", "max_depth", "min_mag", "mag_comp_regime",
        "generic_regime", "region_filled", "region_class", "has_fd",
    ]
    versions = table(data, "versions_qc.csv.gz", keys + fields)
    params = table(data, "version_params.csv.gz", ["vid", "Mcat_fc"])
    v = (m[m.split != "embargo"].merge(versions, on=keys, validate="one_to_one")
         .merge(params, on="vid", validate="one_to_one").sort_values(["t0", "vid"]))
    if v.split.value_counts().to_dict() != {"dev": 85, "test": 67} or v.isna().any().any():
        raise ValueError("Missing release metadata")
    valid = ((v.ms_time < v.cat_end) & (v.cat_end <= v.creation_time)
             & (v.creation_time <= v.update_time)
             & (v.creation_time - v.ms_time).between(DAY, WEEK)
             & v.has_fd & ~v.region_filled & v.region_class.eq("['SphRegionCircle']")
             & (v.min_depth <= v.max_depth) & (v.reg_radius > 0))
    if not valid.all():
        raise ValueError("Invalid issue chronology or region")
    return v


def issue_rows(v):
    for r in v.itertuples():
        obs = sorted((b["magnitude"], b["count"]) for b in json.loads(r.obs))
        if ([m for m, _ in obs] != list(range(3, 8)) or
                any(type(n) is not int or n < 0 for _, n in obs) or
                any(a[1] < b[1] for a, b in zip(obs, obs[1:]))):
            raise ValueError(f"Invalid historical counts for {r.event}")
        yield dict(
            id=r.event, split=r.split, **{f"n{int(m)}": n for m, n in obs},
            age=(r.cat_end - r.ms_time) / DAY, start=(r.t0 - r.ms_time) / DAY,
            mag=r.magMain, mcat=r.Mcat_fc, lat=r.ms_lat, lon=r.ms_lon, depth=r.ms_depth,
            reg_lat=r.reg_lat, reg_lon=r.reg_lon, radius=r.reg_radius,
            min_depth=r.min_depth, max_depth=r.max_depth, min_mag=r.min_mag,
            cat_count=int(r.cat_count), cat_maxmag=r.cat_maxmag, ms_time=int(r.ms_time),
            cat_end=int(r.cat_end), t0=r.t0, t1=r.t0 + WEEK, update=r.update_time,
            lead=(r.t0 - r.update_time) / 1000, creation_time=r.creation_time,
            index_time=r.index_time, mag_comp_regime=r.mag_comp_regime,
            generic_regime=r.generic_regime,
        )


def angle(lat, lon, other_lat, other_lon):
    """Central angle in degrees, including across the antimeridian."""
    a, b = np.radians(lat), np.radians(other_lat)
    h = (np.sin((a - b) / 2) ** 2 +
         np.cos(a) * np.cos(b) * np.sin(np.radians(lon - other_lon) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def observed_counts(data, v):
    """Reconstruct counts using the V5.23 ComCat geometry and maturity rules."""
    name = "catalog_download.json"
    meta = json.loads(checked(name, (data / name).read_bytes()))
    cutoff = pd.Timestamp(meta["started_utc"]).value // 1_000_000 - 4 * WEEK
    ids = table(data, "versions_qc.csv.gz", ["vid", "all_ids", "ms_id", "ms_ids", "ev_time"])
    catalog = table(data, "comcat_region_extracts.csv.gz", [
        "query_event", "q_lat", "q_lon", "q_radius", "id", "type", "time",
        "latitude", "longitude", "depth", "mag",
    ])
    t = pd.to_datetime(catalog.time, utc=True, format="ISO8601")
    if t.isna().any():
        raise ValueError("Missing catalog time")
    catalog["ms"] = (t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)
    groups = catalog.groupby("query_event")
    counts = {}
    for r in v.merge(ids, on="vid", validate="one_to_one").itertuples():
        if not (r.ev_time - 60 * DAY <= r.t0 and r.t0 + WEEK <= cutoff):
            raise ValueError("Incomplete time coverage")
        rows = groups.get_group(r.event)  # Missing query must fail, never count as zero.
        bounds = rows[["q_lat", "q_lon", "q_radius"]].drop_duplicates().to_numpy()
        if bounds.shape != (1, 3) or not np.isfinite(bounds).all():
            raise ValueError("Ambiguous ComCat bounds")
        lat, lon, radius = bounds[0]
        # OAF uses 111.12 km/degree. ComCat's request radius was rounded to 0.001 km.
        extent = angle(r.reg_lat, r.reg_lon, lat, lon) + r.reg_radius / 111.12
        if np.radians(extent) * 6371 > round(radius, 3):
            raise ValueError("ComCat does not cover the whole OAF circle")
        excluded = {r.event, r.ms_id, *json.loads(r.all_ids)}
        if isinstance(r.ms_ids, str):
            excluded.update(json.loads(r.ms_ids))
        window = rows[rows.type.eq("earthquake") & ~rows.id.isin(excluded)
                      & rows.ms.between(r.t0, r.t0 + WEEK, inclusive="left")]
        if (not window.id.is_unique or window.id.isna().any() or
                not np.isfinite(window[["latitude", "longitude", "depth", "mag"]]).all().all()):
            raise ValueError("Ambiguous verification event")
        distance = angle(r.reg_lat, r.reg_lon, window.latitude, window.longitude) * 111.12
        mags = window.loc[(distance <= r.reg_radius) &
                          window.depth.between(r.min_depth, r.max_depth), "mag"]
        for m in (3, 4):
            counts[r.vid, m] = int((mags >= m - 0.05).sum())
    return counts


def verification(data, v):
    counts = observed_counts(data, v)
    scores = table(data, "scored.csv.gz", [
        "vid", "kind", "label", "above_main", "mag", "prob", "t0", "t1", "N", "hit", "complete",
    ])
    selected = scores[scores.vid.isin(v.vid) & scores.kind.eq("issued") &
                      scores.label.eq("1 Week") & ~scores.above_main & scores.mag.isin([3, 4])]
    if (len(selected) != 2 * len(v) or not selected.complete.all()
            or not selected.prob.between(0, 1).all()):
        raise ValueError("Missing or invalid weekly forecasts")
    ref = selected.set_index(["vid", "mag"])
    if not ref.index.is_unique:
        raise ValueError("Repeated weekly forecast")
    labels, controls = [], []
    for r in v.itertuples():
        y, p = {"id": r.event}, {"id": r.event}
        for m in (3, 4):
            row = ref.loc[(r.vid, m), :]
            n = counts[r.vid, m]
            if (row.t0, row.t1, row.N, row.hit) != (r.t0, r.t0 + WEEK, n, int(n > 0)):
                raise ValueError("Unmatched weekly window or ComCat count")
            y[f"y{m}"] = int(n > 0)
            p[f"p{m}"] = row.prob
        labels.append(y)
        controls.append(p)
    return pd.DataFrame(labels), pd.DataFrame(controls)


def build(data, out, manifest=None):
    v = releases(data, manifest)
    issues = pd.DataFrame(issue_rows(v))
    if not np.isfinite(issues.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite issue field")
    labels, controls = verification(data, v)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("issues", issues), ("labels", labels), ("controls", controls)):
        path = out / f"{name}.csv"
        if not path.exists():
            frame.to_csv(path, index=False, mode="x")
        pd.testing.assert_frame_equal(frame, pd.read_csv(path, float_precision="round_trip"),
                                      check_exact=True)
    print(f"Verified {len(issues)} releases, both weekly thresholds and all ComCat counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="extracted V5.23 data directory")
    parser.add_argument("--manifest", type=Path, help="local copy of the pinned release manifest")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "oaf")
    args = parser.parse_args()
    build(args.data, args.out, args.manifest)
