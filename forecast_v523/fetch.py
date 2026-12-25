"""Fetch public ComCat product metadata. No target catalogs or scoring."""
import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from subprocess import run

API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
KEYS = "event vid source code update_time t0".split()
FIELDS = KEYS + "index_time forecast_url forecast_sha256 data_url data_sha256 status".split()


def products(event, cache):
    if not re.fullmatch("[A-Za-z0-9_-]+", event):
        raise ValueError("Bad event ID")
    path = cache / (event + ".json")
    if path.exists():
        payload = json.loads(path.read_bytes())
    else:
        # Both forms request the same public resource.
        for query in (f"format=geojson&eventid={event}", f"eventid={event}&format=geojson"):
            resp = run(["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "6",
                        "--max-time", "22", f"{API}?{query}&includesuperseded=true"],
                       capture_output=True)
            if resp.returncode:
                continue
            try:
                payload = json.loads(resp.stdout)
            except ValueError:
                continue
            if isinstance(payload, dict) and "properties" in payload:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(resp.stdout)
                tmp.replace(path)
                break
        else:
            raise OSError("No valid ComCat response")
    return payload["properties"].get("products", {}).get("oaf", [])


def check(row, items):
    out = {k: row[k] for k in KEYS}
    if items is None:
        return dict(out, status="unavailable")
    matches = [p for p in items if p.get("source") == row["source"] == "us"
               and p.get("type") == "oaf" and p.get("status") == "UPDATE"
               and p.get("code") == row["code"]
               and str(p.get("updateTime")) == row["update_time"]]
    if len(matches) != 1:
        return dict(out, status="missing" if not matches else "ambiguous")
    product, = matches
    try:
        out["index_time"] = int(product["indexTime"])
        if out["index_time"] <= 0:
            raise ValueError
        for name, key in (("forecast.json", "forecast"), ("forecast_data.json", "data")):
            obj = product["contents"][name]
            digest = b64decode(obj["sha256"], validate=True)
            if len(digest) != 32 or not obj["url"].startswith("https://earthquake.usgs.gov/product/oaf/"):
                raise ValueError
            out[key + "_url"] = obj["url"]
            out[key + "_sha256"] = digest.hex()
    except (KeyError, TypeError, ValueError):
        return dict(out, status="incomplete")
    return dict(out, status="ok")


def fetch(cohort, cache, dest):
    cache.mkdir(exist_ok=True, parents=True)
    with cohort.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def fetch_one(event):
        try:
            return products(event, cache)
        except (KeyError, OSError, TypeError, ValueError):
            return None

    events = list(dict.fromkeys(r["event"] for r in rows))
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {e: pool.submit(fetch_one, e) for e in events}
        with dest.open("x", newline="") as stream:
            wr = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            wr.writeheader()
            for row in rows:
                wr.writerow(check(row, tasks[row["event"]].result()))
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "cache", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    fetch(args.cohort, args.cache, args.dest)
