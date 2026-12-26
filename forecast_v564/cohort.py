"""V5.64: original USGS 30-day issues with a short observation history.

Use only archive cell definitions, issue metadata and original geometry.
The index-time check is separate and mandatory before any scoring.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v523.download import fetch
from forecast_v523.fetch import products
from forecast_v531.cohort import aliases
from forecast_v551.cohort import DAY, EVENT, FIELDS, GEO, META, WEEKS, angle, checked
from forecast_v555.cohort import geom, overlap
from forecast_v561.modern import RESERVATION_PINS, ROOT, prior_frame, reservations

START = pd.Timestamp("2026-09-23").value // 10**6
END = pd.Timestamp("2026-11-22").value // 10**6
PIN63 = "a4eed1291eaa8ccaa394a17a3e2ac483c0b222ab9b95615905f62e8e538ae1ac"
K = ["vid", "t0", "t1"]


def eligible(d, etas):
    return ((d.source == "us") & d.has_fd & ~d.region_filled &
            d.model_name.str.startswith("Reasenberg-Jones", na=False) &
            ~d.event.isin(etas | {EVENT}) & (d.region_class == "['SphRegionCircle']") &
            (d.ms_time >= pd.Timestamp("2026-01-01").value // 10**6) &
            (d.cat_end > d.ms_time) & (d.cat_end - d.ms_time < 60*DAY) &
            (d.cat_end <= d.creation_time) & (d.creation_time <= d.update_time) &
            (d.update_time <= d.t0 - 300000) & (d.t1 - d.t0 == 30*DAY) &
            (d.t0 >= START) & (d.t1 <= END) &
            (111.12*angle(34.5, -118, d.reg_lat, d.reg_lon) > 600 + d.reg_radius))


def reserve(v, raw):
    """Earlier screens, including failed products. No target queries."""
    meta = raw.parent / "meta"
    meta.mkdir(exist_ok=True, parents=True)
    p63 = ROOT / "results/v5.63/screen.csv"
    if sha256(p63.read_bytes()).hexdigest() != PIN63:
        raise ValueError("Changed V5.63 reservation")
    s63 = pd.read_csv(p63, usecols=["t1", "event"])
    if not s63.t1.le(START).all():
        raise ValueError("V5.63 intersects autumn")
    seen = reservations() | set(s63.event)
    sealed, cells, requests = set(), [], []
    for key in RESERVATION_PINS:
        p = prior_frame(key, K + GEO + ["event", "update_time", "code", "data_sha256"])
        tag = int(key.split("/")[1].split(".")[1])
        if tag == 32:  # issue hash inventory only
            continue
        if tag in WEEKS | {24, 35, 42, 43}:
            p["t1"] = p.t0 + 7*DAY
        if tag == 43:
            sealed.update(p.event)
        active = p[(p.t1 > START) & (p.t0 < END)].copy()
        if active.empty:
            continue
        if tag in {24, 42, 43}:
            requests.extend(active.itertuples())
            continue
        if not set(GEO) <= set(active.columns):
            active = active.merge(v[["vid"]+GEO], on="vid", how="left", validate="many_to_one")
        if not np.isfinite(active[GEO].to_numpy()).all():
            raise ValueError("Missing prior circle")
        cells.extend(active[["t0", "t1"]+GEO].itertuples(index=False, name=None))

    def prior_geometry(r):
        update = str(int(r.update_time))
        digest, error = fetch(dict(source="us", code=r.code, update_time=update), "forecast_data", raw)
        path = raw / update / "forecast_data.json"
        if error or digest != r.data_sha256:
            raise ValueError("Unverified prior issue geometry")
        return (r.t0, r.t1, *geom(json.loads(path.read_bytes()))[:3])

    def official_ids(event):
        products(event, meta)
        obj = json.loads((meta / (event + ".json")).read_bytes())
        return {event, obj["id"]} | set(obj["properties"]["ids"].strip(",").split(","))

    with ThreadPoolExecutor(5) as pool:
        cells.extend(pool.map(prior_geometry, requests))
        for ids in pool.map(official_ids, sorted(sealed)):
            sealed.update(ids)
    for r in v[v.event.isin(seen)].itertuples():
        seen.update(aliases(r))
    for r in v[v.event.isin(sealed)].itertuples():
        sealed.update(aliases(r))
    return cells, sealed, seen


def select(d, prior, sealed, seen):
    occupied, used, picks = list(prior), set(sealed), []
    if not np.isfinite(d[GEO].to_numpy()).all():
        raise ValueError("Missing candidate circle")
    for r in d.sort_values(["t0", "update_time", "vid"]).itertuples():
        ids = aliases(r)
        cell = (r.t0, r.t1, r.reg_lat, r.reg_lon, r.reg_radius)
        if ids & used or any(overlap(p, cell) for p in occupied):
            continue
        picks.append(r.Index)
        used.update(ids)
        occupied.append(cell)
    out = d.loc[picks, FIELDS+["t1", "age"]+GEO+["all_ids", "ms_ids", "ms_id"]].copy()
    out["new_mainshock"] = [not bool(aliases(r) & seen) for r in out.itertuples()]
    return out.reset_index(drop=True)


def screen(data, raw):
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), usecols=META,
                    low_memory=False, float_precision="round_trip")
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=K+["kind", "above_main", "mag", "label"])
    w = w[(w.kind == "issued") & (w.label == "1 Month") & ~w.above_main & w.mag.isin([3, 4])]
    if w.duplicated(["vid", "mag"]).any():
        raise ValueError("Duplicate bin")
    windows = w[w.mag == 3][K].merge(w[w.mag == 4][K], on=K, validate="one_to_one")
    d = v.merge(windows, on="vid", validate="one_to_one")
    etas = set(v.loc[v.model_name.str.startswith("Epidemic", na=False), "event"])
    d = d[eligible(d, etas)].copy()
    d["age"] = (d.creation_time - d.ms_time) / DAY
    print("Before reservations:", len(d), "issues,", d.event.nunique(), "sequences")
    return select(d, *reserve(v, raw))


if __name__ == "__main__":
    rows = screen(Path(sys.argv[1]), Path(sys.argv[2]))
    rows.to_csv(sys.argv[3], index=False, mode="x")
    print("Selected:", len(rows), "new sequences:", int(rows.new_mainshock.sum()))
