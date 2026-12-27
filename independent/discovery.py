"""Reproduce the release-availability screen without loading targets or scoring forecasts.

Run from the repository root with four paths: USGS metadata directory, OAF data
directory, archived JSONL manifest and its appended JSONL records, in that order.
"""
import base64
import csv
import gzip
import json
import math
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

RESULTS = Path("results")
HOUR = 3_600_000
CUTOFF = 1792854000000
MISSING = ("us7000twyw", 1794339043790)


def rows(name):
    with (RESULTS / name).open() as f:
        yield from csv.DictReader(f)


def exclusions(data):
    seen = set()
    with gzip.open(data / "versions_qc.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            aliases = [r["event"], r["code"], r["ms_id"],
                       *json.loads(r["ms_ids"] or "[]"), *json.loads(r["all_ids"] or "[]")]
            seen.update(a.lower() for a in aliases if a)
    for path in ("oaf/manifest.csv", "m4/late_manifest.csv", "m4/autumn_manifest.csv"):
        seen.update(a.lower() for r in rows(path) for a in (r["event"], r["code"]))
    reserved = {a.lower() for r in rows("m4binary/reserved.csv") for a in r["aliases"].split("|")}
    return seen, reserved


def inventory(manifest, additions, seen, reserved):
    original = manifest.read_bytes()
    raw = original + additions.read_bytes()
    assert sha256(original).hexdigest() == "7e37eacfcc694ba29369cce11165a81c5d4a02eaaff1e1a131fb5033534e258e"
    digest = sha256(raw).hexdigest()
    assert digest == "42a8cf93a7471a3331887d155efd4a7413a3576d80fe61ed70c6745738697486"
    records = list(map(json.loads, raw.splitlines()))
    ids, remaining, by_url = set(), set(), {}
    for r in records:
        if not r["path"].startswith("raw/oaf/"):
            continue
        url = r["url"]
        code, network, _, name = url.split("/")[-4:]
        assert network == "us" and name == "forecast.json" and url not in by_url
        event = r["path"].split("/")[2].lower()
        ids.add(event)
        if not {event, code.lower()} & (seen | reserved):
            remaining.add(event)
        by_url[url] = r
    counts = dict(repository="tjnewton/llm-aftershock-forecast",
                  revision="8417592480cfe9dcf6aa5100a1ca912175d280f4",
                  original_sha256=sha256(original).hexdigest(), manifest_sha256=digest,
                  rows=len(records), forecast_json=len(by_url),
                  forecast_data_json=sum(r["url"].endswith("/forecast_data.json") for r in records),
                  ids=len(ids), historical_or_v523_ids=len(ids & seen), reserved_ids=len(ids & reserved),
                  overlap_ids=len(ids & seen & reserved), remaining_ids=len(remaining))
    assert len(ids) == 260 and len(remaining) == 13
    return counts, remaining, by_url


def protected(origin, coordinates):
    if not 1767225600000 <= origin < 1798761600000:  # 2026 UTC
        return False
    lon, lat = coordinates[:2]
    a, b, delta = map(math.radians, [34.5, lat, -118 - lon])
    h = math.sin((a-b)/2)**2 + math.cos(a)*math.cos(b)*math.sin(delta/2)**2
    return 2 * 6371 * math.asin(math.sqrt(h)) <= 600


def weekly_clock(source, update, digest, check_activity=False):
    raw = (source / f"{update}.json").read_bytes()
    assert sha256(raw).hexdigest() == digest
    d = json.loads(raw)
    week, = (w for w in d["forecast"] if w["label"] == "1 Week")
    t0, t1 = week["timeStart"], week["timeEnd"]
    assert t1 - t0 == 168 * HOUR
    clock = dict(update_time=update, t0=t0, t1=t1, forecast_sha256=digest)
    if check_activity:
        clock["n3"], = (r["count"] for r in d["observations"] if r["magnitude"] == 3)
    return clock


def recovered(source):
    event, update = MISSING
    r, = (r for r in rows("m4/autumn_manifest.csv")
          if (r["event"], int(r["update_time"])) == MISSING)
    assert r["status"] == "ok"
    clock = weekly_clock(source, update, r["forecast_sha256"], check_activity=True)
    index, start = int(r["index_time"]), int(r["t0"])
    assert max(update, index) < start == clock["t0"] and clock["n3"] < 1
    return dict(event=event, index_time=index, status=r["status"], **clock, exclusion="inactive")


def screen(source, event, excluded, by_url, candidates):
    raw = gzip.decompress((source / f"{event}.geojson.gz").read_bytes())
    d = json.loads(raw)
    assert d["id"].lower() == event
    p = d["properties"]
    origin = p["time"]
    info = dict(event=event, geojson_sha256=sha256(raw).hexdigest())
    if protected(origin, d["geometry"]["coordinates"]):
        return dict(info, exclusion="protected_2026_cap")
    aliases = set(p["ids"].lower().strip(",").split(","))
    if aliases & excluded:
        return dict(info, exclusion="alias_overlap")
    if origin + 169 * HOUR <= CUTOFF:
        return dict(info, exclusion="nominal_window_before_cutoff")
    before = len(candidates)
    for z in sorted(p["products"].get("oaf", []), key=lambda z: z["updateTime"]):
        update = z["updateTime"]
        if z["source"] != "us" or z["status"] != "UPDATE" or update < CUTOFF:
            continue
        if not 23 * HOUR < update - origin < 169 * HOUR:
            continue
        product = z["contents"]["forecast.json"]
        r = by_url[product["url"]]
        assert r["path"] == f"raw/oaf/{event}/{update}.json"
        digest = base64.b64decode(product["sha256"], validate=True).hex()
        assert digest == r["sha256"]
        clock = weekly_clock(source, update, digest)
        index = z["indexTime"]
        assert update > clock["t0"] and index > clock["t0"]
        candidates.append(dict(event=event, revised_origin=origin, index_time=index, **clock,
                               update_lag_ms=update-clock["t0"], index_lag_ms=index-clock["t0"],
                               exclusion="late_update_and_index"))
    count = len(candidates) - before
    assert count > 0
    return dict(info, exclusion="late_update_and_index", products=count)


def main(source, data, manifest, additions):
    seen, reserved = exclusions(data)
    archive, remaining, by_url = inventory(manifest, additions, seen, reserved)
    candidates = []
    events = [screen(source, event, seen | reserved, by_url, candidates) for event in sorted(remaining)]
    assert len(candidates) == 25
    timely = sum(max(c["update_time"], c["index_time"]) < c["t0"] for c in candidates)
    summary = dict(archive=archive, cutoff_ms=CUTOFF, nominal_hours_open=[23, 169],
                   event_exclusions=Counter(e["exclusion"] for e in events), events=events,
                   candidate_products=len(candidates),
                   distinct_event_starts=len({(c["event"], c["t0"]) for c in candidates}),
                   timely_products=timely, recovered_autumn_product=recovered(source))
    out = RESULTS / "independent"
    out.mkdir(parents=True, exist_ok=True)
    (out / "discovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "discovery.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=candidates[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(candidates)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
