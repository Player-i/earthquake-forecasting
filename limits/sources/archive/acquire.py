"""Produce regional catalog splits from pinned monthly files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.request import urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
REPO = "TheShelterApp/earthquakes-feed"
REV = "beeeb1a341911021d4ff465f280321864702bbc9"
INDEX = f"https://raw.githubusercontent.com/{REPO}/{REV}/knowledge/index/history.json"
PIN = "eed39d0cd90bac66007743ef1d3e9c82ce964518b0e2970adca25a71c079280c"
SCHEMA = pa.schema([("id", pa.large_string()), ("t", pa.int64())] +
                   [(name, pa.float64()) for name in ["lat", "lon", "depth", "mag"]])
SPLITS = [("train", "2000-01", "2017-01"), ("test", "2017-01", "2023-01")]


def get(path, url, pin):
    if path.is_file():
        raw = path.read_bytes()
    else:
        for i in range(5):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read()
                break
            except OSError:
                if i == 4:
                    raise
                sleep(2 ** i)
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"SHA-256 mismatch in {path.name}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def months(source):
    index = json.loads(get(BASE / "history.json", INDEX, PIN))
    rows = [r for r in index["raw"] if r["source"] == source
            and SPLITS[0][1] <= r["period"] < SPLITS[-1][2]]
    dates = pd.date_range("2000-01-01", "2023-01-01", freq="MS", tz="UTC")
    rows.sort(key=lambda row: row["period"])
    if [r["period"] for r in rows] != dates[:-1].strftime("%Y-%m").tolist():
        raise ValueError("Expected one source file per calendar month")
    for row, start, stop in zip(rows, dates[:-1], dates[1:]):
        if (pd.Timestamp(row["start"]) != start or pd.Timestamp(row["end"]) != stop
                or row["fetch_min_magnitude"] is not None):
            raise ValueError("Unexpected date range or magnitude query")
    return rows


def load_month(row):
    data = get(BASE / row["source"] / row["asset"], row["url"], row["sha256"])
    with pa.CompressedInputStream(pa.BufferReader(data), "zstd") as stream:
        header, *lines = stream.read().splitlines()
    meta = json.loads(header)
    if (meta["period"] != row["period"] or meta["source"] != row["source"]
            or meta["rows"] != len(lines) or row["rows"] != len(lines)
            or meta["start"] != row["start"] or meta["end"] != row["end"]):
        raise ValueError("Monthly file and manifest disagree")
    out = []
    for line in lines:
        r = json.loads(line)
        f = r["fields"]
        if f.get("EventType") not in (None, "", "earthquake"):
            continue
        if any(r.get(k) is None for k in ["lat", "lon", "depth", "mag"]):
            continue
        if row["source"]=="emsc" and f.get("evtype") not in ("ke","se",None,""):continue
        if -5 <= r["depth"] <= 700 and 2.95 <= r["mag"] < 10:
            if not r["providerEventId"] or r["provider"] != row["source"]:
                raise ValueError("Missing ID or provider")
            out.append((str(r["providerEventId"]),r["eventTimeMs"],r["lat"],r["lon"],r["depth"],r["mag"]))
    return out

def main(source):
    manifest=months(source)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for tag, start, stop in SPLITS:
            files = [r for r in manifest if start <= r["period"] < stop]
            records = [rec for batch in pool.map(load_month, files) for rec in batch]
            frame = pd.DataFrame(records, columns=SCHEMA.names)
            frame = frame.astype({"t": "int64", **dict.fromkeys(SCHEMA.names[2:], "float64")})
            dt = pd.to_datetime(frame.t, unit="ms", utc=True)
            if not ((dt >= f"{start}-01") & (dt < f"{stop}-01")).all():
                raise ValueError("Origin outside split window")
            frame = frame.sort_values(["t", "id"]).drop_duplicates(SCHEMA.names[1:])
            if not frame.id.is_unique or frame.isna().any().any():
                raise ValueError("Duplicate IDs or missing records")
            output = BASE / source / f"{tag}.parquet"
            pq.write_table(pa.Table.from_pandas(frame,schema=SCHEMA,preserve_index=False),output)
            pd.testing.assert_frame_equal(frame.reset_index(drop=True),pd.read_parquet(output))
            print(source,tag,sha256(output.read_bytes()).hexdigest(),flush=True)

if __name__=="__main__":
    for source in ("nrcan","ncedc","emsc"):main(source)
