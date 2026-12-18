"""Enumerate ComCat OAF sequences for an independent autumn replay."""
import json
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from subprocess import check_output
import sys

from forecast_v523.fetch import API, products


def discover(folder):
    folder.mkdir(parents=True,exist_ok=True)
    url = API+"?format=geojson&producttype=oaf&starttime=2026-01-01&endtime=2026-12-31"
    path = folder/"2026.json"
    if not path.exists():
        path.write_bytes(check_output(["curl","-fsSL","--proto","=https","--max-time","60",url]))
    records = json.loads(path.read_bytes())["features"]
    events = sorted(r["id"] for r in records if "2026-09-23" <= datetime.fromtimestamp(
        r["properties"]["time"]/1000,timezone.utc).date().isoformat() <= "2026-11-12")
    with ThreadPoolExecutor(4) as pool:
        for event,rows in zip(events,pool.map(lambda e:products(e,folder),events),strict=True):
            print(event,len(rows),flush=True)
    return events


if __name__=="__main__":
    discover(Path(sys.argv[1]))
