"""Download the pinned Chile catalog and split by UTC origin time.

Run with python acquire.py in an environment with pandas and pyarrow.
The optional --verify-training flag also cross-checks a CSN scraper snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import urllib.request

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/"
PRIMARY = RAW + ("leandruko/sismos-Chile/"
                 "80348b75e33ca5bbb9ed24227df2bd88b01bc921/terremotos.csv")
PRIMARY_SHA256 = "bda1101dd22b04606a4bbfc18ac59aa5249719d73c2e813db6bf6ba3bc31a661"
CHECK = RAW + ("alleida23/Chile_Recent_Earthquakes/"
               "3134b414bafb0981e5e85ed0b710d5c08344ac2e/"
               "Datasets/chile_earthquakes_last_X_days.csv")
CHECK_SHA256 = "831b28b5f487995eaace00ac17ecb7922ba5bb19df459b461ba2dada04b748ae"
LAT = (-56, -17)
LON = (-77, -65)
DEPTH = (-5, 700)
MAG_MIN = 2.95
START, SPLIT, END = "2000-01-01", "2017-01-01", "2024-01-01"
COLUMNS = ["id", "t", "lat", "lon", "depth", "mag"]
SCHEMA = pa.schema([("id", pa.large_string()), ("t", pa.int64())] +
                   [(name, pa.float64()) for name in COLUMNS[2:]])


def download(url, sha256):
    path = ROOT / url.rsplit("/", 1)[-1]
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Digest mismatch for {path.name}")
    if not path.exists():
        path.write_bytes(data)
    return path


def read_raw(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        assert header == ["UTC Date", "Profoundity", "Magnitude", "Date",
                          "Hour", "Location", "Latitude", "Longitude"]
        for i, row in enumerate(reader, start=1):
            # The CSV writer quoted the entire record if the place name
            # contained a comma. Decode the nested CSV record in those cases.
            if len(row) == 1:
                row = next(csv.reader(row))
            if len(row) != len(header):
                raise ValueError(f"Malformed source record {i}")
            stamp, depth, mag, _, _, _, lat, lon = row
            if not START <= stamp < END:
                continue
            yield (f"csn:{i}", stamp, float(lat), float(lon),
                   float(depth.removesuffix(" km")), float(mag.split()[0]))


def convert(frame):
    frame = frame.loc[
        frame.lat.between(*LAT) & frame.lon.between(*LON) &
        frame.depth.between(*DEPTH) & (frame.mag >= MAG_MIN)
    ].copy()
    utc = pd.to_datetime(frame.t, format="%Y-%m-%d %H:%M:%S", utc=True)
    frame["t"] = utc.dt.as_unit("ms").astype("int64")
    return (frame.drop_duplicates(COLUMNS[1:])
            .sort_values(["t", "id"]).reset_index(drop=True))


def verify_training(frame):
    path = download(CHECK, CHECK_SHA256)
    other = pd.read_csv(path)
    start = "2010-01-02"
    other = other[(other["Fecha UTC"] >= start) & (other["Fecha UTC"] < SPLIT)]
    coords = other["Latitud / Longitud"].str.extract(r"^([+-]?\d+\.\d+)\s*([+-]?\d+\.\d+)$").astype(float)
    compare = convert(pd.DataFrame({
        "id": other["URL"], "t": other["Fecha UTC"],
        "lat": coords[0], "lon": coords[1],
        "depth": other["Profundidad"].str.split().str[0].astype(float),
        "mag": other["Magnitud"].str.split().str[0].astype(float),
    }))
    train = frame[frame.t >= pd.Timestamp(start, tz="UTC").value // 1_000_000]
    compared = train.merge(compare, on=COLUMNS[1:], how="outer", indicator=True)
    print("Training overlap with CSN scraper", compared["_merge"].value_counts().to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-training", action="store_true")
    args = parser.parse_args()
    source = download(PRIMARY, PRIMARY_SHA256)
    raw = pd.DataFrame(read_raw(source), columns=COLUMNS)
    for name, subset in [("train", raw.t < SPLIT), ("test", raw.t >= SPLIT)]:
        frame = convert(raw[subset])
        if name == "train":
            print("Training events", len(frame))
            if args.verify_training:
                verify_training(frame)
        table = pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False)
        pq.write_table(table, ROOT / f"{name}.parquet", compression="zstd")


if __name__ == "__main__":
    main()
