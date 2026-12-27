"""Rebuild the Chile CSN development, historical context and 2024 release."""
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
import csv

import pandas as pd


BASE = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/"
EARLIER = (RAW + "leandruko/sismos-Chile/80348b75e33ca5bbb9ed24227df2bd88b01bc921/terremotos.csv",
           "bda1101dd22b04606a4bbfc18ac59aa5249719d73c2e813db6bf6ba3bc31a661")
RECENT = (RAW + "aalvarezq/Sismos-en-Chile/885a1932503126594fd77a72a7f320f3ff974ec0/data/sismos.csv",
          "834e3fb9718f937f730b135258ac5fd14e6d2633301d0e2c518018cf3982a6ab")
BOX = (-56, -17, -77, -65)
COLUMNS = ["id", "t", "lat", "lon", "depth", "mag"]


def download(url, digest):
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError("CSN source digest mismatch")
    return data


def normalize(frame, start, stop):
    s, n, w, e = BOX
    keep = (frame.lat.between(s, n) & frame.lon.between(w, e) &
            frame.depth.between(-5, 700) & (frame.mag >= 2.95))
    frame = frame.loc[keep, COLUMNS].copy()
    dt = pd.to_datetime(frame.t, format="%Y-%m-%d %H:%M:%S", utc=True)
    if not ((dt >= start) & (dt < stop)).all():
        raise ValueError("Origin time outside expected interval")
    frame["t"] = dt.dt.as_unit("ms").astype("int64")
    frame = frame.drop_duplicates(COLUMNS[1:]).sort_values(["t", "id"], ignore_index=True)
    if not frame.id.is_unique or frame.isna().any().any() or not frame.mag.lt(10).all():
        raise ValueError("Invalid data or duplicate ID")
    return frame


def train(raw):
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(reader)
    if header != ["UTC Date", "Profoundity", "Magnitude", "Date",
                  "Hour", "Location", "Latitude", "Longitude"]:
        raise ValueError("Unexpected earlier CSN header")
    rows = []
    for i, row in enumerate(reader, start=1):
        if len(row) == 1:
            row = next(csv.reader(row))
        if not "2000" <= row[0] < "2017":
            continue
        date, depth, mag, _, _, _, lat, lon = row
        rows.append((f"csn:{i}", date, float(lat), float(lon),
                     float(depth.removesuffix(" km")), float(mag.split()[0])))
    return normalize(pd.DataFrame(rows, columns=COLUMNS), "2000-01-01", "2017-01-01")


def split(src, start, stop):
    d = src.loc[(src["Fecha UTC"] >= start) & (src["Fecha UTC"] < stop)]
    frame = pd.DataFrame({
        "id": "csn2:" + (d.index + 1).astype(str),
        "t": d["Fecha UTC"], "lat": d.Latitud.astype(float),
        "lon": d.Longitud.astype(float),
        "depth": d["Profundidad (km)"].str.split().str[0].astype(float),
        "mag": d.Magnitud.str.split().str[0].astype(float),
    })
    return normalize(frame, start, stop)


def save(frame, tag):
    out = BASE / f"{tag}.parquet"
    frame.to_parquet(out, compression="zstd", index=False)
    pd.testing.assert_frame_equal(frame, pd.read_parquet(out))
    print(tag, sha256(out.read_bytes()).hexdigest())


def main():
    original = train(download(*EARLIER))
    recent = pd.read_csv(BytesIO(download(*RECENT)), encoding="utf-8-sig", dtype=str)
    overlap = split(recent, "2016-01-01", "2017-01-01")
    previous = original[original.t >= pd.Timestamp("2016-01-01", tz="UTC").value // 1000000]
    cols = COLUMNS[1:]
    pd.testing.assert_frame_equal(previous[cols].sort_values(cols, ignore_index=True),
                                  overlap[cols].sort_values(cols, ignore_index=True))
    if len(overlap) != 4348:
        raise ValueError("Unexpected training overlap")
    save(original, "train")
    save(split(recent, "2017-01-01", "2024-01-01"), "history")
    save(split(recent, "2024-01-01", "2025-01-01"), "test")


if __name__ == "__main__":
    main()
