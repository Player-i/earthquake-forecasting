"""Fetch a pinned raw CENC Ms3.0 snapshot and prepare two UTC catalog files."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent
COMMIT = "84153c60ed1fd6f9ad0dbb9df32e11027c31a788"
RAW = ROOT / "20240509_china3ms.csv"
URL = ("https://raw.githubusercontent.com/Weixi-tian/EarthquakeNPP-China/"
       f"{COMMIT}/Datasets/CENC/data/raw/{RAW.name}")
PIN = "43e55c02ede629664c0c9394c55074078edbf4accd5c07e7dbd167ed4a27537e"


def acquire():
    data = RAW.read_bytes() if RAW.exists() else urlopen(URL, timeout=90).read()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Raw CENC file did not match its SHA-256 pin")
    if not RAW.exists():
        RAW.write_bytes(data)
    source = pd.read_csv(RAW)
    x = source.rename(columns={"Latitude": "lat", "Longitude": "lon",
                               "Depth": "depth", "Magnitude": "mag"})
    x["id"] = "cenc:" + (x.index + 2).astype(str)
    # The source uses Beijing local time (UTC+8) without a zone suffix.
    x["utc"] = (pd.to_datetime(x.Time, format="%Y-%m-%dT%H:%M:%S")
                .dt.tz_localize("UTC+08:00").dt.tz_convert("UTC"))
    x["t"] = x.utc.astype("datetime64[ms, UTC]").astype("int64")
    x = x.loc[(x.utc >= "2009-01-01") & (x.utc < "2024-01-01")
              & x.mag.ge(2.95) & x.depth.between(-5, 700)
              & x.lat.between(18, 54) & x.lon.between(73, 135)].copy()

    # Five duplicate pairs in this snapshot. Every pair matches to the second,
    # at the same magnitude and within 0.03 degrees on each axis.
    dup = x[x.duplicated(["t", "mag"], keep=False)]
    assert len(dup) == 10
    for _, group in dup.groupby(["t", "mag"]):
        assert len(group) == 2
        for column in ("lat", "lon"):
            assert group[column].max() - group[column].min() <= 0.030001
    x = x.drop_duplicates(["t", "mag"], keep="last")

    for split, start, stop in [("train", "2009-01-01", "2017-01-01"),
                               ("test", "2017-01-01", "2024-01-01")]:
        frame = x.loc[(x.utc >= start) & (x.utc < stop),
                      ["id", "t", "lat", "lon", "depth", "mag"]]
        frame = frame.sort_values(["t", "id"], ignore_index=True)
        assert frame.id.is_unique and frame.notna().all().all()
        months = pd.to_datetime(frame.t, unit="ms").dt.to_period("M")
        assert list(months.unique()) == list(pd.period_range(start, stop, freq="M")[:-1])
        path = ROOT / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        print(split, len(frame), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    acquire()
