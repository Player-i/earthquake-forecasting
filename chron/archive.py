"""Offline single-case M4+ check. Run python -m chron.archive DATA (V5.23 tables).

The separate December ComCat snapshot cannot verify M3+ or the full autumn pair.
No inputs or results from this module enter training or the V5.24 replay.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from chron import refresh
from m4binary import refresh as original
from oaf import panel
from results.m4.check_autumn import require

ROOT = panel.ROOT / "results/chron"
MANIFEST = "3ecd016a4b3c733d89277a856529fd6aa913d090e71d502a41bdbcd7c40d78e5"
ALIASES = {"ci41572064", "ew1793730460", "us7000tvs2"}
KM_PER_DEG = math.pi * 6371 / 180


def millis(value):
    require(value.endswith("Z"), "Expected UTC timestamp")
    return round(datetime.fromisoformat(value[:-1] + "+00:00").timestamp()*1000)


def sources(folder, r):
    raw = (folder / "manifest.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST, "Changed archive manifest")
    product, catalog, metadata = entries = list(map(json.loads, raw.splitlines()))
    blobs = []
    for entry in entries:
        blob = (folder / Path(entry["path"]).name).read_bytes()
        require(len(blob) == entry["bytes"] and not entry["gzip"] and
                sha256(blob).hexdigest() == entry["sha256"] == entry["content_sha256"],
                "Changed archive file")
        blobs.append(blob)
    meta = json.loads(blobs[2])
    require(product["sha256"] == r.forecast_sha256 and product["url"] ==
            f"https://earthquake.usgs.gov/product/oaf/{r.code}/us/{r.update}/forecast.json"
            and catalog["url"] == metadata["url"] == meta["query_url"]
            and meta["event_id"] == r.id, "Archive identity mismatch")
    now = datetime.now(timezone.utc).timestamp()*1000
    require(r.index_time <= millis(product["retrieved_utc"]) <= millis(catalog["retrieved_utc"])
            <= millis(metadata["retrieved_utc"]) <= now, "Invalid retrieval time")
    return json.loads(blobs[0]), blobs[1].decode(), meta, catalog


def reference(product, r):
    week, = [w for w in product["forecast"] if w["label"] == "1 Week"]
    require(product["creationTime"] == r.cat_end and week["timeStart"] == r.t0
            and week["timeEnd"] == r.t1, "Different issued week")
    params = product["model"]["parameters"]
    require(params["regionType"] == "circle" and params["regionRadius"] == r.radius
            and params["regionCenterLat"] == round(r.reg_lat, 4)
            and params["regionCenterLon"] == round(r.reg_lon, 4)
            and params["Mcat"] == r.mcat and params["magMain"] == r.mag,
            "Different issued region or mainshock")
    obs = sorted((a["magnitude"], a["count"]) for a in product["observations"])
    for level, (mag, count) in zip(range(3, 8), obs, strict=True):
        require(level == mag and type(count) is int and count == getattr(r, f"n{level}"),
                "Different issued observations")
    p, = [b["probability"] for b in week["bins"] if b["magnitude"] == 4]
    require(type(p) is float and 0 < p < 1, "Invalid issued probability")
    return p


def coverage(meta, r, retrieved):
    url = urlsplit(meta["query_url"])
    require(url._replace(query="").geturl() == original.SERVICE, "Different FDSN service")
    q = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
    require(set(q) == {"starttime", "endtime", "latitude", "longitude", "maxradiuskm",
                       "minmagnitude", "eventtype", "format", "orderby"}
            and all(len(v) == 1 for v in q.values()), "Incomplete or filtered query")
    q = {k: v[0] for k, v in q.items()}
    require(q["format"] == "csv" and q["orderby"] == "time-asc"
            and q["eventtype"] == "earthquake"
            and float(q["minmagnitude"]) == meta["min_mag"] == 3, "Different catalog filters")
    start, end = (millis(q[k] + "Z") for k in ("starttime", "endtime"))
    require(start == meta["catalog_start_ms"]//1000*1000 <= meta["catalog_start_ms"] <= r.t0
            and r.t1 + 4*panel.WEEK <= end == meta["catalog_end_ms"] <= retrieved,
            "Incomplete or immature week")
    lat, lon, radius = (float(q[k]) for k in ("latitude", "longitude", "maxradiuskm"))
    require(lat == round(meta["center_lat"], 4) and lon == round(meta["center_lon"], 4)
            and radius == round(meta["radius_km"], 1), "Different catalog region")
    # Use the rounded query center, not the metadata center. Convert the OAF
    # angular radius to ComCat km before applying the spherical triangle inequality.
    needed = KM_PER_DEG * (panel.angle(lat, lon, r.reg_lat, r.reg_lon) + r.radius/111.12)
    require(radius >= needed, "Catalog misses part of issued circle")
    return dict(start=start, end=end, lat=lat, lon=lon, radius=radius, required_km=needed)


def outcome(content, count, r, aliases, area, retrieved):
    reader = csv.DictReader(StringIO(content), strict=True)
    rows = list(reader)
    require(type(count) is int and count == len(rows) < 20000, "Incomplete response")
    seen = set()
    previous = area["start"]
    hits = 0
    for a in rows:
        key = a["id"]
        require(None not in a and None not in a.values() and key.strip() and key not in seen
                and a["type"] == "earthquake", "Invalid record or duplicate ID")
        seen.add(key)
        t = millis(a["time"])
        require(previous <= t <= area["end"] and t <= millis(a["updated"]) <= retrieved,
                "Invalid catalog clock")
        previous = t
        lat, lon, depth, mag = (float(a[k]) for k in ("latitude", "longitude", "depth", "mag"))
        require(-90 <= lat <= 90 and -180 <= lon <= 180 and math.isfinite(depth)
                and math.isfinite(mag) and mag >= 3 and
                KM_PER_DEG*panel.angle(area["lat"], area["lon"], lat, lon) <= area["radius"],
                "Invalid catalog geometry or magnitude")
        if (key not in aliases and r.t0 <= t < r.t1 and mag >= 3.95
                and r.min_depth <= depth <= r.max_depth
                and 111.12*panel.angle(r.reg_lat, r.reg_lon, lat, lon) <= r.radius):
            hits += 1
    require(r.id in seen, "Missing mainshock")
    return int(hits > 0)


def aggregate(model, p, ref, y):
    lp, base = (math.log(v) if y else math.log1p(-v) for v in (p, ref))
    return dict(panel="autumn", stratum="active", model=model, target="M4", n=1,
                hits4=y, expected4=p, usgs_expected4=ref, logscore=lp, usgs_logscore=base,
                gain=math.exp(lp-base), nats=lp-base, ceiling=math.exp(-base),
                brier=(p-y)**2, usgs_brier=(ref-y)**2)


def check(data):
    pair, forecasts = refresh.frozen()
    r = pair[1]
    excluded = original.version_aliases(data, pair)[1]
    require(excluded == ALIASES, "Different California aliases")
    product, content, meta, catalog = sources(ROOT / "source", r)
    ref = reference(product, r)
    require(ref == original.reference(data, [r])[0, 1], "Different issued probability")
    retrieved = millis(catalog["retrieved_utc"])
    area = coverage(meta, r, retrieved)
    y = outcome(content, meta["expected_rows"], r, excluded, area, retrieved)
    scores = pd.DataFrame([aggregate(name, p[1, 1], ref, y)
                           for name, p in zip(refresh.MODELS, forecasts, strict=True)])
    raw = scores.to_csv(index=False).encode()
    record = dict(
        scope="Retrospective single case only. No pooling. V5.24 pair still pending.",
        coverage="1 of 2 active issues, M4+ only. M3.0 catalog misses M2.95 to <3.0.",
        vid=r.vid, aliases=sorted(excluded), t0=original.utc(r.t0), t1_exclusive=original.utc(r.t1),
        mature_from_utc=original.utc(r.t1 + 4*panel.WEEK), query=area,
        retrieved_utc=catalog["retrieved_utc"], catalog_rows=meta["expected_rows"],
        manifest_sha256=MANIFEST, forecast_sha256=r.forecast_sha256,
        catalog_sha256=catalog["sha256"], forecasts_sha256=refresh.FORECAST_SHA256,
        lock_sha256=refresh.LOCKS, scores_sha256=sha256(raw).hexdigest(),
        archive_sha256={k: panel.PINS[k] for k in (original.VERSIONS, original.ISSUED)})
    for name, blob in [("archive.json", (json.dumps(record, indent=2, allow_nan=False)+"\n").encode()),
                       ("archive.csv", raw)]:
        path = ROOT / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        require(path.read_bytes() == blob, f"Changed result {path}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(check(parser.parse_args().data).to_string(index=False))
