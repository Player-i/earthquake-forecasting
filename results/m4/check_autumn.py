"""Offline V5.24 replay of both active autumn weeks. Write a new aggregate CSV.

python -m results.m4.check_autumn CACHE OUTPUT
CACHE needs EVENT.targets, EVENT.json and products/UPDATE/{forecast,forecast_data}.json.
The original manifest pins all except the event detail, which supplies aliases and
publication metadata. Never download replacements or score an incomplete pair.
"""
import argparse
from base64 import b64decode
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from m4 import freeze
from oaf import exact, score
from oaf.panel import DAY, WEEK, angle

HOUR = DAY // 24


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, digest):
    if not path.is_file():
        raise ValueError(f"Missing original V5.24 file: {path}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"Changed V5.24 file: {path}")
    return json.loads(raw)


def active_issues():
    freeze.verify()
    m = freeze.read("autumn_manifest")
    x = freeze.read("autumn_issues")
    p = freeze.read("autumn_predictions")
    require(m.event.is_unique and m.vid.is_unique and x.id.is_unique and p.id.is_unique
            and len(x) == len(p) == 11, "Incomplete or ambiguous frozen panel")
    # Match all shared forecast fields, including clocks, counts and boundaries.
    rows = x.merge(p, validate="one_to_one").merge(
        m[m.status == "ok"].rename(columns={"event": "id", "update_time": "update"}),
        validate="one_to_one")
    require(len(rows) == 11 and (rows.active == (rows.n3 >= 1)).all()
            and rows.active.sum() == 2, "Expected both frozen active issues")
    return rows[rows.active].sort_values("t0")


def aliases(detail, main, r):
    """Recheck the first US update in the V5.24 47–49 hour discovery window."""
    props = detail["properties"]
    ids = set(props["ids"].strip(",").split(","))
    issued = set(main["mainshock_id_list"])
    require(detail["id"] == r.id and r.id in ids and main["mainshock_event_id"] in issued
            and r.code in ids | issued and ids & issued and all(ids | issued),
            "Mainshock alias mismatch")
    products = [v for v in props["products"]["oaf"]
                if v["source"] == "us" and v["status"] == "UPDATE"
                and 47*HOUR <= int(v["updateTime"]) - props["time"] <= 49*HOUR]
    first = min(int(v["updateTime"]) for v in products)
    product, = [v for v in products if int(v["updateTime"]) == first]
    require(product["type"] == "oaf" and product["code"] == r.code and first == r.update
            and int(product["indexTime"]) == r.index_time and r.vid == f"{r.id}/{first}",
            "Different OAF release")
    for file, expected in (("forecast.json", r.forecast_sha256),
                           ("forecast_data.json", r.data_sha256)):
        require(b64decode(product["contents"][file]["sha256"], validate=True).hex() == expected,
                "Different published product digest")
    return ids | issued


def history(data, forecast, r):
    """Check M3–M7 counts against the technical catalog as in V5.23 decoder.read."""
    require(data["results"]["catalog_start_time"] <= r.cat_end <= data["creation_time_millis"]
            <= r.update <= min(w["timeStart"] for w in forecast["forecast"]), "Invalid catalog clock")
    rows = exact._catalog(r, data)
    obs = sorted((v["magnitude"], v["count"]) for v in forecast["observations"])
    for level, (m, count) in zip(range(3, 8), obs, strict=True):
        actual = sum(a.time >= r.ms_time + 3 and a.mag >= level - .05 for a in rows)
        require(m == level and type(count) is int and count == actual == getattr(r, f"n{level}"),
                "Issued count mismatch")


def issue(cache, r):
    folder = cache / "products" / str(r.update)
    f = pinned(folder / "forecast.json", r.forecast_sha256)
    data = pinned(folder / "forecast_data.json", r.data_sha256)
    main, params = data["mainshock"], data["parameters"]
    excluded = aliases(json.loads((cache / f"{r.id}.json").read_bytes()), main, r)
    w, = [a for a in f["forecast"] if a["label"] == "1 Week"]
    require(main["mainshock_time"] == r.ms_time and r.eligible_ms <= r.cat_end
            and data["results"]["catalog_end_time"] == r.cat_end == f["creationTime"]
            == r.creation_time == r.ms_time + 2*DAY <= r.update <= r.index_time < r.t0
            and w["timeStart"] == r.t0 == (r.creation_time//HOUR + 1)*HOUR
            and w["timeEnd"] == r.t1 == r.t0 + WEEK, "Issue clock mismatch")
    region = params["aftershock_search_region"]
    lat, lon = region["center"]["lat"], region["center"]["lon"]
    radius, low, high = region["radius"], params["min_depth"], params["max_depth"]
    # magMain in the issue archive is rounded to hundredths.
    require(math.isclose(main["mainshock_mag"], r.mag, rel_tol=0, abs_tol=.005001)
            and "SphRegionCircle" in region and radius > 0 and low <= high
            and -90 <= lat <= 90 and -180 <= lon <= 180 and np.allclose(
                [lat, lon, radius, low, high, main["mainshock_lat"], main["mainshock_lon"],
                 main["mainshock_depth"], f["model"]["parameters"]["Mcat"]],
                [r.reg_lat, r.reg_lon, r.radius, r.min_depth, r.max_depth, r.lat, r.lon,
                 r.depth, r.mcat], atol=1e-8, rtol=0), "Issue geometry or magnitude mismatch")
    history(data, f, r)
    ref = []
    for level in (3, 4):
        p, = [b["probability"] for b in w["bins"] if b["magnitude"] == level]
        ref.append(p)
    return ref, excluded, (lat, lon, radius, low, high)


def iso(t):
    return datetime.fromtimestamp(t/1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def targets(payload, r, excluded, bounds):
    """Require the original padded FDSN query, then restrict to the exact OAF cell."""
    lat, lon, radius, low, high = bounds
    meta, records = payload["metadata"], payload["features"]
    require(payload["type"] == "FeatureCollection" and isinstance(records, list)
            and meta["status"] == 200 and type(meta["generated"]) is int
            and meta["generated"] >= r.t1 + 4*WEEK and type(meta["count"]) is int
            and meta["count"] == len(records) < 20000, "Immature or incomplete V5.24 response")
    query = dict(format="geojson", starttime=iso(r.t0), endtime=iso(r.t1),
                 latitude=round(lat, 6), longitude=round(lon, 6),
                 maxradiuskm=round(1.02*radius + 2, 3), minmagnitude=2.95,
                 eventtype="earthquake", orderby="time-asc")
    url = urlsplit(meta["url"])
    require(url.hostname == "earthquake.usgs.gov" and url.path == "/fdsnws/event/1/query"
            and parse_qs(url.query, keep_blank_values=True) == {k: [str(v)] for k, v in query.items()},
            "Different target query")
    seen, mags = set(), []
    for a in records:
        key, props = a["id"], a["properties"]
        require(isinstance(key, str) and key and key not in seen, "Missing or repeated target ID")
        require(type(props["time"]) is int, "Invalid target time")
        seen.add(key)
        if key in excluded or props["type"] != "earthquake" or not r.t0 <= props["time"] < r.t1:
            continue
        x, y, z = a["geometry"]["coordinates"]
        require(-180 <= x <= 180 and -90 <= y <= 90 and math.isfinite(z)
                and math.isfinite(props["mag"]), "Invalid target record")
        if low <= z <= high and 111.12*angle(lat, lon, y, x) <= radius:
            mags.append(props["mag"])
    return [int(any(m >= level - .05 for m in mags)) for level in (3, 4)]


def check(cache, output):
    rows = active_issues()
    if output.exists():
        raise FileExistsError(f"Use a new CSV path: {output}")
    pair = list(rows.itertuples())
    payloads = [pinned(cache / f"{r.id}.targets", r.labels_sha256) for r in pair]
    issues = [issue(cache, r) for r in pair]
    require(issues[0][1].isdisjoint(issues[1][1]), "Shared mainshock alias")
    y = np.array([targets(raw, r, ids, bounds)
                  for r, raw, (_, ids, bounds) in zip(pair, payloads, issues, strict=True)])
    u = np.array([v[0] for v in issues])
    p = score.pair(rows, "selected")
    ref, ref_brier = score.scores(u, y)
    lp, brier = score.scores(p, y)
    result = pd.DataFrame(dict(
        panel="autumn", stratum="active", model="selected", target=["joint", "M3", "M4"],
        n=len(rows), hits3=y[:, 0].sum(), hits4=y[:, 1].sum(),
        gain=np.exp((lp-ref).mean(axis=0)), nats=(lp-ref).sum(axis=0),
        ceiling=np.exp(-ref.mean(axis=0)), brier=brier.mean(axis=0),
        usgs_brier=ref_brier.mean(axis=0), expected4=p[:, 1].sum(), usgs_expected4=u[:, 1].sum()))
    result.to_csv(output, index=False, mode="x")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(check(args.cache, args.output).to_string(index=False))
