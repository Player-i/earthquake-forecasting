"""Rebuild EMSC/CSEM reports for 2023-01-01 ≤ origin < 2026-06-01 (UTC).

Uses the history files through July 5, 2023, then the EMSC provenance
of the feed archives. Do not substitute combined event parameters.
"""
from datetime import datetime
import tarfile
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from hashlib import sha256
from time import sleep
from urllib.request import urlopen
import json
from concurrent.futures import ThreadPoolExecutor
BASE = Path(__file__).resolve().parent
REV = '8ec7908f6906621861699e89f40b46371aa15cfa'
ROOT = f"https://raw.githubusercontent.com/TheShelterApp/earthquakes-feed/{REV}/knowledge/index"
PINS = {"history":"eed39d0cd90bac66007743ef1d3e9c82ce964518b0e2970adca25a71c079280c",
        "backfill":"a86c74c38bbb229935b564af100c796e87a573c0bf84ef0d4bc13e8525e11902",
        "archives":"abdbfb48596eae339b2e68dd321e534fc8a941730cbede35dca98a4aba30198d",
        "remediation":"6332b0f81093386ce280bc3e55ed75ee360804a8032e1b0d83bd687ab3a2f5d7"}

def get(name, url, pin):
    path = BASE / "cache" / name
    if path.is_file():
        data = path.read_bytes()
    else:
        for i in range(5):
            try:
                with urlopen(url, timeout=90) as r:
                    data=r.read()
                break
            except OSError:
                if i == 4:
                    raise
                sleep(2**i)
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"Asset hash mismatch for {name}")
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    return data

def index(name):
    return json.loads(get(f"{name}.json",f"{ROOT}/{name}.json",PINS[name]))

def asset(row):
    return get(row["asset"],row["url"],row["sha256"])

START, JOIN, STOP = "2023-01-01", "2023-07-06", "2026-06-01"
SCHEMA = pa.schema([("id",pa.large_string()), ("t",pa.int64())] +
                   [(name,pa.float64()) for name in ("lat","lon","depth","mag")])
OUTPUT = BASE / "emsc_202301_202605.parquet"


def dates(start,stop):
    return pd.date_range(start,stop,inclusive="left",tz="UTC").strftime("%Y-%m-%d").tolist()


def plan():
    cursor = index("backfill")
    emsc = cursor["providers"]["emsc"]
    if (cursor["targetStart"] != JOIN or emsc["filledBackTo"] != JOIN
            or not emsc["done"] or emsc["failures"] or emsc.get("saturatedDays")
            or cursor.get("dispatched")):
        raise ValueError("Unresolved EMSC backfill")
    if any(r["provider"]=="emsc" and JOIN <= r["day"] < STOP
           for r in index("remediation")["raw"]):
        raise ValueError("Unexpected EMSC remediation in study window")
    raw = sorted([r for r in index("history")["raw"]
                  if r["source"]=="emsc" and START[:7] <= r["period"] <= JOIN[:7]],
                 key=lambda r:r["period"])
    archives = sorted([r for r in index("archives")["list"]
                       if JOIN[:7] <= r["period"] <= STOP[:7]],
                      key=lambda r:r["period"])
    history_days = []
    for r in raw:
        first = pd.Timestamp(r["period"]+"-01",tz="UTC")
        last = min(first + pd.offsets.MonthBegin(),pd.Timestamp(JOIN,tz="UTC"))
        if (pd.Timestamp(r["start"]) != first or pd.Timestamp(r["end"]) != last
                or r["fetch_min_magnitude"] is not None or r["provider_count"] != r["rows"]):
            raise ValueError("Incomplete EMSC history range")
        history_days.extend(dates(first,last))
    if history_days != dates(START,JOIN):
        raise ValueError("Missing or overlapping EMSC history days")
    # Read June as a buffer only. A merged event's home day may differ from
    # the provider origin. Always bound by EMSC's own time on output.
    if (any(r["needs_reroll"] for r in archives) or
            [d for r in archives for d in r["days"]] != dates(JOIN,"2026-07-01")):
        raise ValueError("Missing, overlapping or unstable archived days")
    return raw+archives


def normalize(o,raw):
    f = o["fields"]
    if (f.get("EventType") not in (None,"","earthquake")
            or f.get("evtype") not in ("ke","se",None,"")
            or any(o.get(k) is None for k in SCHEMA.names[2:])
            or not (-5 <= o["depth"] <= 700 and 2.95 <= o["mag"] < 10)):
        return None
    eid = o["providerEventId" if raw else "native_id"]
    if not eid or o["provider"] != "emsc":
        raise ValueError("Missing EMSC ID or provider")
    if raw:
        t = o["eventTimeMs"]
    else:
        origin = datetime.fromisoformat(o["event_time"].replace("Z","+00:00"))
        if origin.utcoffset() is None:
            raise ValueError("Missing origin time zone")
        t = round(origin.timestamp()*1000)
    return str(eid),t,o["lat"],o["lon"],o["depth"],o["mag"]


def read_raw(r,stream):
    header,*lines = stream.read().splitlines()
    meta = json.loads(header)
    if (meta["rows"] != len(lines)
            or any(meta[k]!=r[k] for k in ("source","period","start","end","rows",
                                            "fetch_min_magnitude","provider_count"))):
        raise ValueError("EMSC history header mismatch")
    for line in lines:
        yield json.loads(line)


def read_archive(r,stream):
    days,meta,n = [],None,0
    with tarfile.open(fileobj=stream,mode="r|") as tf:
        for m in tf:
            if not m.isfile():
                raise ValueError("Unexpected archive member")
            f = tf.extractfile(m)
            if m.name=="_archive.json":
                meta = json.load(f)
                continue
            day = r["period"]+"-"+m.name.removesuffix(".ndjson")
            if not m.name.endswith(".ndjson") or day not in r["days"]:
                raise ValueError("Unexpected day partition")
            days.append(day)
            has_provider = False
            for line in f:
                n += 1
                if b'"emsc"' not in line:
                    continue
                for o in json.loads(line)["properties"]["feed"]["provenance"]:
                    if o["provider"]=="emsc":
                        has_provider = True
                        yield o
            if day < STOP and not has_provider:
                raise ValueError("No EMSC source records for an archived day")
    if (days != r["days"] or n != r["count"] or not meta
            or any(meta[k]!=r[k] for k in ("period","edition","count","days"))):
        raise ValueError("Monthly archive metadata mismatch")


def load(r):
    raw = r.get("source")=="emsc"
    reader = read_raw if raw else read_archive
    with pa.CompressedInputStream(pa.BufferReader(asset(r)),"zstd") as stream:
        return [record for o in reader(r,stream) if (record:=normalize(o,raw)) is not None]


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        frame = pd.DataFrame([x for batch in pool.map(load,plan()) for x in batch],
                             columns=SCHEMA.names)
    frame = frame.astype({"t":"int64",**dict.fromkeys(SCHEMA.names[2:],"float64")})
    dt = pd.to_datetime(frame.t,unit="ms",utc=True)
    frame = frame.loc[(dt>=START) & (dt<STOP)]
    frame = frame.sort_values(["t","id"]).drop_duplicates(SCHEMA.names[1:])
    if not frame.id.is_unique or frame.isna().any().any():
        raise ValueError("Conflicting provider ID or missing field")
    if pd.to_datetime(frame.t,unit="ms",utc=True).dt.strftime("%Y-%m-%d").unique().tolist() != dates(START,STOP):
        raise ValueError("Missing a UTC day of EMSC data")
    pq.write_table(pa.Table.from_pandas(frame,schema=SCHEMA,preserve_index=False),OUTPUT)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True),pd.read_parquet(OUTPUT))
    print(sha256(OUTPUT.read_bytes()).hexdigest(), OUTPUT.name)


if __name__ == "__main__":
    main()
