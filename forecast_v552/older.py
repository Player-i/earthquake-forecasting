"""Metadata-only eligibility audit of older USGS OAF and ETAS products.

This program never loads observed counts, hit flags, probability values, target
catalogs, or other assessment data. Fetches event/product metadata and, solely
for ETAS schema inspection, original forecast payload structure.
"""
import argparse
import base64
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.fetch import API, products
from forecast_v523.labels import checked

FIRST_YEAR = 2016
LAST_YEAR = 2023
EARLY_CUTOFF = pd.Timestamp("2024-12-01", tz="UTC").value // 10**6
SEALED_START = pd.Timestamp("2025-12-01", tz="UTC").value // 10**6
SEALED_END = pd.Timestamp("2026-01-01", tz="UTC").value // 10**6
AUTUMN_CUTOFF = pd.Timestamp("2026-10-01", tz="UTC").value // 10**6
EVENT_PR = "pr2020007007"


def request(url, dst):
    """Reuse an external cache or fetch an exact public URL."""
    if not url.startswith("https://earthquake.usgs.gov/"):
        raise ValueError("Unsupported URL")
    if not dst.exists():
        response = subprocess.run(
            ["curl", "-fsSL", "--proto", "=https", "--max-time", "60",
             "-o", str(dst.with_suffix(".part")), url], capture_output=True)
        if response.returncode:
            raise OSError(f"curl return code {response.returncode}")
        body = dst.with_suffix(".part").read_bytes()
        json.loads(body)
        dst.with_suffix(".part").replace(dst)
    return json.loads(dst.read_bytes())


def yearly(cache):
    out = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        url = (f"{API}?format=geojson&producttype=oaf"
               f"&starttime={year}-01-01&endtime={year+1}-01-01")
        dst = cache/f"{year}.json"
        try:
            obj = request(url, dst)
            ids = [v["id"] for v in obj["features"]]
            if len(ids) != obj["metadata"]["count"] or len(set(ids)) != len(ids):
                raise ValueError("Incomplete event discovery")
            out.append(dict(year=year, query=url, event_ids=sorted(ids),
                            status="ok", sha256=sha256(dst.read_bytes()).hexdigest()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            out.append(dict(year=year, query=url, status="unavailable",
                            reason=str(exc)))
    return out


def paired(w, label, high):
    q = w[(w.kind == "issued") & (w.label == label) &
          ~w.above_main & w.mag.isin([3., float(high)])]
    if q.duplicated(["vid", "mag"]).any():
        raise ValueError("Repeated issued bin")
    keys = ["vid", "t0", "t1"]
    return q[q.mag == 3.][keys].merge(q[q.mag == high][keys], on=keys,
                                       validate="one_to_one")


def match(row, details):
    found = [p for p in details
             if p.get("type") == "oaf" and p.get("status") == "UPDATE"
             and p.get("source") == row.source and p.get("code") == row.code
             and p.get("updateTime") == row.update_time]
    if len(found) != 1:
        return None
    return found[0]


def has_hash(product, name):
    if product is None:
        return False
    try:
        obj = product["contents"][name]
        return (obj["url"].startswith("https://earthquake.usgs.gov/product/oaf/")
                and len(base64.b64decode(obj["sha256"], validate=True)) == 32)
    except (KeyError, ValueError, TypeError):
        return False


def timing(row, p):
    if p is None:
        return "unmatched"
    stamp = p.get("indexTime")
    if type(stamp) is not int or stamp <= 0 or row.update_time > stamp:
        return "unknown"
    if stamp >= row.t0:
        return "late"
    if row.t0-stamp < 300_000:
        return "short_lead"
    return "ok"


def puerto_rico(versions, windows, details):
    d = versions[(versions.event == EVENT_PR) & versions.has_fd &
                 ~versions.region_filled &
                 (versions.region_class == "['SphRegionCircle']")]
    w = windows[windows.vid.isin(d.vid)]
    out = []
    for label, days in (("1 Day", 1), ("1 Week", 7), ("1 Month", 30)):
        for high in (4., 5.):
            q = paired(w, label, high).merge(d, on="vid", validate="one_to_one")
            q = q[(q.t1 < EARLY_CUTOFF) & (q.t0 > q.update_time) &
                  (q.creation_time >= q.cat_end) &
                  (q.update_time >= q.creation_time) &
                  (q.t1-q.t0 == days*DAY)]
            rows = []
            for r in q.sort_values(["t0", "vid"]).itertuples():
                p = match(r, details)
                rows.append(dict(vid=r.vid, t0=int(r.t0), t1=int(r.t1),
                                 status=timing(r, p),
                                 index_time=p.get("indexTime") if p else None,
                                 forecast_hash=has_hash(p, "forecast.json"),
                                 data_hash=has_hash(p, "forecast_data.json"),
                                 inline=bool(p and "" in p["contents"])))
            out.append(dict(label=label, high=int(high), candidates=len(rows),
                            on_time=sum(r["status"] == "ok" for r in rows),
                            late=sum(r["status"] == "late" for r in rows), rows=rows))
    return out


def etas_products(versions, details):
    rows = []
    for event, g in versions.groupby("event", sort=True):
        products_for_event = details.get(event, [])
        matched = [match(r, products_for_event) for r in g.itertuples()]
        hits = [p for p in matched if p is not None]
        rows.append(dict(event=event, archive_versions=len(g), archive_fd=int(g.has_fd.sum()),
                         official_matched=len(hits),
                         official_fd=sum("forecast_data.json" in v["contents"] for v in hits),
                         forecast_json=sum("forecast.json" in v["contents"] for v in hits),
                         inline=sum("" in v["contents"] for v in hits)))
    return rows


def etas_schema(versions, windows, details, cache):
    """Inspect structural keys of one earliest verified non-embargoed release per event."""
    w = windows[(windows.kind == "issued") & ~windows.above_main &
                (windows.mag == 3.) & (windows.label == "1 Week") &
                (windows.t1 <= AUTUMN_CUTOFF) &
                ~((windows.t0 < SEALED_END) & (windows.t1 > SEALED_START))]
    d = versions.merge(w[["vid","t0","t1"]], on="vid", validate="one_to_one")
    result = []
    for event, g in d.groupby("event", sort=True):
        sample = None
        for r in g.sort_values(["update_time", "vid"]).itertuples():
            p = match(r, details.get(event, []))
            if (timing(r, p) != "ok" or not has_hash(p, "forecast.json")):
                continue
            f = p["contents"]["forecast.json"]
            dst = cache/f"{event}-{r.update_time}.forecast.json"
            try:
                obj = request(f["url"], dst)
                digest = sha256(dst.read_bytes()).hexdigest()
                if digest != base64.b64decode(f["sha256"], validate=True).hex():
                    raise ValueError("Forecast digest mismatch")
                params = obj.get("model", {}).get("parameters", {})
                geo = [params.get(k) for k in ("regionCenterLat", "regionCenterLon", "regionRadius")]
                circle = (params.get("regionType") == "circle"
                          and all(type(x) in (float, int) and math.isfinite(x) for x in geo)
                          and abs(geo[0]) <= 90 and abs(geo[1]) <= 360 and geo[2] > 0)
                sample = dict(event=event, vid=r.vid, sha256=digest,
                              declared_circle=bool(circle),
                              index_time=p["indexTime"], t0=int(r.t0),
                              top_keys=sorted(obj),
                              model_keys=sorted(obj.get("model", {})),
                              parameter_keys=sorted(obj.get("model", {}).get("parameters", {})),
                              status="ok")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                sample = dict(event=event, vid=r.vid, status="unavailable", reason=str(exc))
            break
        if sample is None:
            sample = dict(event=event, status="no_on_time_direct_release")
        result.append(sample)
    return result


def run(data, cache, schema=True):
    cache.mkdir(exist_ok=True, parents=True)
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False,
                    usecols=["vid", "event", "ms_time", "update_time", "has_fd",
                             "code", "source", "creation_time", "region_class",
                             "region_filled", "cat_end", "model_name"])
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=["vid", "kind", "label", "mag", "above_main", "t0", "t1"])
    etas = v[v.model_name.str.contains("Epidemic-Type|ETAS", case=False, regex=True, na=False)]
    details = {}
    metadata = []
    for event in sorted(set(etas.event) | {EVENT_PR, "ci38457511"}):
        try:
            details[event] = products(event, cache)
            metadata.append(dict(event=event, status="ok", products=len(details[event]),
                                 sha256=sha256((cache/f"{event}.json").read_bytes()).hexdigest()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            metadata.append(dict(event=event, status="unavailable", reason=str(exc)))
    report = dict(yearly=yearly(cache), metadata=metadata,
                  puerto_rico=puerto_rico(v, w, details.get(EVENT_PR, [])),
                  etas_products=etas_products(etas, details))
    if schema:
        report["etas_schema"] = etas_schema(etas, w, details, cache)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--skip-schema", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.data, args.cache, not args.skip_schema), indent=2))
