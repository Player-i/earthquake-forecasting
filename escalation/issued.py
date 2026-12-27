"""Import the 47 active OAF releases and their original one-week probabilities.

Only delayed_labels() reads verification fields or the ComCat extract. Neither
issued() nor the CLI calls it. In the V5.23 archive, the issued probabilities
share a CSV with retrospective results. Select columns at parse time, before
filtering any rows. Never select issues based on verification availability.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from oaf import panel

DATA = Path(os.environ.get("QUAKE_WORKDIR", "/workspace/quake-work")) / "oaf/files/data"
OAF = panel.ROOT / "results/oaf"
CACHE = panel.ROOT / "acquisition/cache"
LEVELS = (4, 5, 6)
ISSUES_SHA256 = "5f5f975960f265a91b8b9e8dcd53d340fc34e491f7ee314f80ddc53b51c854e0"
ARCHIVE = ("https://github.com/azaho/sci-archive1/releases/download/sci-06/"
           "06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2.zip")
KEYS = ["vid", "event", "update_time", "reg_radius", "t0", "t1", "mag"]
FORECAST = KEYS + ["kind", "label", "above_main", "prob"]


def _active(data):
    # panel.releases checks the US source, code, update and pre-start index,
    # catalog cutoff, and unfilled circular geometry on the pinned manifest.
    v = panel.releases(Path(data), OAF / "manifest.csv").reset_index(drop=True)
    raw = (OAF / "issues.csv").read_bytes()
    if sha256(raw).hexdigest() != ISSUES_SHA256:
        raise ValueError("Changed OAF panel")
    x = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    # Includes the exact center, radius, depth limits and historical counts.
    pd.testing.assert_frame_equal(x, pd.DataFrame(panel.issue_rows(v)), check_exact=True)
    active = x.n3.ge(1)
    x = x.loc[active].reset_index(drop=True)
    v = v.loc[active].reset_index(drop=True)
    if (x.split.value_counts().to_dict() != {"dev": 25, "test": 22}
            or not v.vid.eq(x.id + "/" + x["update"].astype(str)).all()):
        raise ValueError("Wrong active cohort or release identity")
    x[["vid", "code"]] = v[["vid", "code"]]
    return x


def _weekly(rows, x):
    """Require the complete grid of exact issues × fixed magnitude bins."""
    weekly = rows.loc[rows.vid.isin(x.vid) & rows.kind.eq("issued")
                      & rows.label.eq("1 Week") & rows.above_main.eq(False)
                      & rows.mag.isin(LEVELS)]
    keys = x.rename(columns={"id": "event", "update": "update_time", "radius": "reg_radius"})
    grid = keys[KEYS[:-1]].merge(pd.DataFrame({"mag": LEVELS}), how="cross")
    matched = grid.merge(weekly, how="left", on=KEYS, validate="one_to_one", sort=False)
    if len(weekly) != len(grid) or not matched.prob.between(0, 1).all():
        raise ValueError("Missing, mismatched or invalid weekly USGS bin")
    return matched


def issued(data=DATA):
    """Return the original active issue fields plus vid, code and p4, p5, p6."""
    x = _active(data)
    rows = panel.table(Path(data), "scored.csv.gz", FORECAST)
    p = _weekly(rows, x).prob.to_numpy().reshape(len(x), len(LEVELS))
    if (np.diff(p, axis=1) > 0).any():
        raise ValueError("USGS weekly probabilities are not nested")
    x[[f"p{m}" for m in LEVELS]] = p
    return x


def verify_products(frame, cache=CACHE):
    """Independently verify the 46 mirrored raw forecasts, returning missing IDs."""
    manifest = pd.read_csv(BytesIO(panel.checked("manifest.csv", (OAF / "manifest.csv").read_bytes())))
    releases = manifest.set_index("vid")
    missing = []
    for r in frame.itertuples(index=False):
        file = Path(cache) / str(r.update) / "forecast.json"
        if not file.exists():
            missing.append(r.id)
            continue
        raw = file.read_bytes()
        if sha256(raw).hexdigest() != releases.loc[r.vid, "forecast_sha256"]:
            raise ValueError(f"Product checksum mismatch for {r.vid}")
        obj = json.loads(raw)
        week, = [w for w in obj["forecast"] if w["label"] == "1 Week"]
        obs = sorted((b["magnitude"], b["count"]) for b in obj["observations"])
        bins = sorted((b["magnitude"], b["probability"]) for b in week["bins"]
                      if b["magnitude"] in LEVELS)
        # The public JSON displays rounded coordinates and radius. The issue
        # and verification geometry always use the full-precision version table.
        a = obj["model"]["parameters"]
        if not (obj["creationTime"] == r.creation_time
                and (week["timeStart"], week["timeEnd"]) == (r.t0, r.t1)
                and a["regionType"] == "circle" and a["regionRadius"] == round(r.radius, 2)
                and a["regionCenterLat"] == round(r.reg_lat, 4)
                and a["regionCenterLon"] == round(r.reg_lon, 4)
                and a["Mcat"] == r.mcat and a["magMain"] == r.mag
                and obs == [(k, getattr(r, f"n{k}")) for k in range(3, 8)]
                and bins == [(k, getattr(r, f"p{k}")) for k in LEVELS]):
            raise ValueError(f"Product fields disagree for {r.vid}")
    if set(missing) - {"nc75095651"}:
        raise ValueError(f"Unexpected missing raw products {missing}")
    return missing


def _counts(data, x):
    """Apply oaf.panel.observed_counts geometry and 28-day maturity to M4–6."""
    name = "catalog_download.json"
    download = json.loads(panel.checked(name, (data / name).read_bytes()))
    cutoff = pd.Timestamp(download["started_utc"]).value // 1_000_000 - 4 * panel.WEEK
    ids = panel.table(data, "versions_qc.csv.gz", ["vid", "ms_id", "ms_ids", "all_ids", "ev_time"])
    catalog = panel.table(data, "comcat_region_extracts.csv.gz", [
        "query_event", "q_lat", "q_lon", "q_radius", "id", "type", "time",
        "latitude", "longitude", "depth", "mag",
    ])
    times = pd.to_datetime(catalog.time, utc=True, format="ISO8601")
    if times.isna().any():
        raise ValueError("Missing ComCat timestamp")
    catalog["ms"] = (times - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
    queries = catalog.groupby("query_event")
    for r in x.merge(ids, how="left", on="vid", validate="one_to_one").itertuples(index=False):
        if not (r.ev_time - 60 * panel.DAY <= r.t0 and r.t1 <= cutoff):
            raise ValueError(f"Incomplete time coverage for {r.vid}")
        rows = queries.get_group(r.id)
        bounds = rows[["q_lat", "q_lon", "q_radius"]].drop_duplicates().to_numpy()
        if bounds.shape != (1, 3) or not np.isfinite(bounds).all():
            raise ValueError(f"Ambiguous query for {r.vid}")
        lat, lon, radius = bounds[0]
        extent = panel.angle(r.reg_lat, r.reg_lon, lat, lon) + r.radius / 111.12
        if np.radians(extent) * 6371 > round(radius, 3):
            raise ValueError(f"Incomplete circle for {r.vid}")
        aliases = {r.id, r.code, r.ms_id, *json.loads(r.all_ids)}
        if isinstance(r.ms_ids, str):
            aliases.update(json.loads(r.ms_ids))
        week = rows.loc[rows.type.eq("earthquake") & ~rows.id.isin(aliases)
                        & rows.ms.between(r.t0, r.t1, inclusive="left")]
        if (not week.id.is_unique or week.id.isna().any()
                or not np.isfinite(week[["latitude", "longitude", "depth", "mag"]]).all().all()):
            raise ValueError(f"Ambiguous ComCat event for {r.vid}")
        km = panel.angle(r.reg_lat, r.reg_lon, week.latitude, week.longitude) * 111.12
        mags = week.loc[(km <= r.radius) & week.depth.between(r.min_depth, r.max_depth), "mag"]
        yield [int((mags >= m - 0.05).sum()) for m in LEVELS]


def delayed_labels(data=DATA):
    """Call after forecast lock only. Return id, y4, y5, y6 in original issue order."""
    data = Path(data)
    x = _active(data)
    counts = np.array(list(_counts(data, x)))
    rows = panel.table(data, "scored.csv.gz", FORECAST + ["N", "hit", "complete"])
    archived = _weekly(rows, x)
    if (not archived.complete.eq(True).all()
            or not np.array_equal(archived.N.to_numpy(), counts.ravel())
            or not np.array_equal(archived.hit.to_numpy(), counts.ravel() > 0)):
        raise ValueError("Independent ComCat counts and archived weekly bins disagree")
    y = x[["id"]].copy()
    y[[f"y{m}" for m in LEVELS]] = (counts > 0).astype(int)
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Extracted V5.23 files/data")
    parser.add_argument("--out", type=Path, required=True, help="Issued CSV destination")
    parser.add_argument("--cache", type=Path, help="Check raw products in CACHE/<update>/forecast.json")
    args = parser.parse_args()
    if args.out.suffix != ".csv":
        parser.error("--out must end in .csv")
    frame = issued(args.data)
    raw = frame.to_csv(index=False).encode()
    meta = {
        "archive": ARCHIVE, "manifest_revision": panel.MANIFEST,
        "sources_sha256": {"issues.csv": ISSUES_SHA256, **{name: panel.PINS[name] for name in (
            "manifest.csv", "versions_qc.csv.gz", "version_params.csv.gz", "scored.csv.gz")}},
        "projected_columns_scored": FORECAST, "selection": "n3 >= 1, issued, 1 Week, fixed bins",
        "thresholds": LEVELS, "rows": len(frame), "csv_sha256": sha256(raw).hexdigest(),
    }
    if args.cache:
        meta["raw_products_missing"] = verify_products(frame, args.cache)
        meta["raw_products_verified"] = len(frame) - len(meta["raw_products_missing"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for path, blob in ((args.out, raw), (args.out.with_suffix(".json"),
                                        (json.dumps(meta, indent=2) + "\n").encode())):
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        if path.read_bytes() != blob:
            raise ValueError(f"Conflicting existing file {path}")
    print(f"Verified {len(frame)} active releases. CSV SHA-256 {meta['csv_sha256']}")


if __name__ == "__main__":
    main()
