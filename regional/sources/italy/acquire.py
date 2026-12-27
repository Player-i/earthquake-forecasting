"""Build separate national catalog snapshots from verified archived agency responses."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

PIN = "6a9b34e70881d7a5daaa1002f5c19915b2a120fe"
BASE = f"https://raw.githubusercontent.com/researchdocs-math/seismic-memory/{PIN}/"
MANIFEST_HASH = "fa5ee3c1340ab243c38cae115e6eb2fd470bdd54309a91128d8abe1a82f12156"
SOURCE_NOTE_HASH = "2e5a216462606fd42828ed682706aaf3da06f2b5d5e4a452b0bf881dab3265a0"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
BOUNDING_BOX = {"italy": (36, 47, 6, 19), "greece": (33, 42, 19, 29)}
SCHEMA = pa.schema([
    ("id", pa.string()), ("t", pa.int64()), ("lat", pa.float64()),
    ("lon", pa.float64()), ("depth", pa.float64()), ("mag", pa.float64()),
])
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(path, remote, expected):
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(BASE + remote, timeout=90) as response:
            data = response.read()
    if sha(data) != expected:
        raise ValueError(f"Hash mismatch: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def fetch(root):
    manifest = checked_file(root / "download_manifest.json", "data/download_manifest.json", MANIFEST_HASH)
    checked_file(root / "DATA_SOURCES.md", "DATA_SOURCES.md", SOURCE_NOTE_HASH)
    sources = json.loads(manifest.read_bytes())
    names = {"noa_full"} | {f"ingv_{year}" for year in range(2000, 2026)}
    if {s["name"] for s in sources} != names or len(sources) != len(names):
        raise ValueError("Expected 26 INGV annual files and one NOA catalogue")
    def get(src):
        filename = src["name"] + ".txt"
        return checked_file(root / "raw" / filename, "data/raw/" + filename, src["sha256"])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, sources))


def ingv(root, stats):
    for year in range(2000, 2026):
        with (root / "raw" / f"ingv_{year}.txt").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE)
            for record in reader:
                stats["source_rows"] += 1
                if record["EventType"] != "earthquake":
                    stats["excluded_non_earthquake"] += 1
                    continue
                if "CSEM" in record["Author"]:
                    stats["excluded_author_contains_CSEM"] += 1
                    continue
                date = datetime.fromisoformat(record["Time"]).replace(tzinfo=timezone.utc)
                if date.year != year:
                    raise ValueError(f"Unexpected year: {record['#EventID']}")
                yield (record["#EventID"], date, float(record["Latitude"]),
                       float(record["Longitude"]), float(record["Depth/Km"]),
                       float(record["Magnitude"]), record["MagType"])


def noa(root, stats):
    # Full Earthquake Catalogue labels time as GMT and magnitude as local.
    # It contains neither event identifiers nor per-record event types.
    with (root / "raw/noa_full.txt").open(encoding="ascii") as f:
        if "MAGNITUDE" not in next(f) or "(GMT)" not in next(f):
            raise ValueError("Unrecognized NOA header")
        for line in f:
            parts = line.split()
            if not parts:
                continue
            year = int(parts[0])
            if not 2000 <= year < 2026:
                continue
            stats["source_rows"] += 1
            _, month, day, hour, minute, second, lat, lon, dep, mag = parts
            if float(mag) < 2.95:
                stats["excluded_below_2.95"] += 1
                continue
            seconds, _, fraction = second.partition(".")
            date = datetime(year, MONTHS.index(month) + 1, int(day), int(hour),
                            int(minute), int(seconds), int(fraction.ljust(6, "0")),
                            tzinfo=timezone.utc)
            sid = "noa-" + sha(" ".join(parts).encode("ascii"))
            yield sid, date, float(lat), float(lon), float(dep), float(mag), "ML"


def build(name, read, root, output):
    lat0, lat1, lon0, lon1 = BOUNDING_BOX[name]
    stats = Counter()
    scales = Counter()
    counts = Counter()
    seen = set()
    times = {}
    records = {"train": [], "test": []}
    for sid, date, lat, lon, depth, mag, scale in read(root, stats):
        if not all(map(math.isfinite, (lat, lon, depth, mag))) or not sid:
            raise ValueError(f"Bad record {sid}")
        if mag < 2.95:
            stats["excluded_below_2.95"] += 1
            continue
        if not (lat0 <= lat < lat1 and lon0 <= lon < lon1):
            stats["excluded_geography"] += 1
            continue
        if sid in seen:
            raise ValueError(f"Duplicate record {sid}")
        seen.add(sid)
        elapsed = date - EPOCH
        t = (elapsed.days * 86400 + elapsed.seconds) * 1000 + elapsed.microseconds // 1000
        if elapsed.microseconds % 1000:
            times[sid] = date.isoformat()
        counts[date.year] += 1
        scales[scale] += 1
        split = "train" if date.year < 2017 else "test"
        records[split].append((sid, t, lat, lon, depth, mag))
    if set(counts) != set(range(2000, 2026)):
        raise ValueError("Missing year")
    output.mkdir(exist_ok=True, parents=True)
    audit = dict(provider=name, mirror=BASE, source_manifest_sha256=MANIFEST_HASH,
                 bounds_south_north_west_east=BOUNDING_BOX[name], stats=dict(stats),
                 annual_records=dict(sorted(counts.items())), magnitude_types=dict(scales),
                 exact_times_for_submillisecond_rows=times, files={})
    for split, rows in records.items():
        rows.sort(key=lambda r: (r[1], r[0]))
        table = pa.Table.from_arrays(list(zip(*rows)), schema=SCHEMA)
        path = output / f"{split}.parquet"
        pq.write_table(table, path, compression="zstd")
        if not pq.read_table(path).equals(table):
            raise ValueError(f"Failed Parquet round trip {path}")
        audit["files"][path.name] = dict(rows=len(rows), sha256=sha(path.read_bytes()),
                                        first_t=rows[0][1], last_t=rows[-1][1])
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    fetch(args.root)
    build("italy", ingv, args.root, args.root)
    build("greece", noa, args.root, args.root / "greece")


if __name__ == "__main__":
    main()
