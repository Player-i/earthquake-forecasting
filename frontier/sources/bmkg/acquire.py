"""Pinned BMKG RepoGempa v2 acquisition and chronological split. See README.md."""
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.request import urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
REV = "539ed6e461c409da1475781fd57bbc6deaef66ef"
URL = f"https://raw.githubusercontent.com/kekavigi/repo-gempa/{REV}/katalog_gempa_v2/"
PINS = {
    "bmkg_html.sqlite": "13c5333d0d4bf15648c4c0d114771e06e595958e910a0718b500bffe93689cf2",
    "extract_tsv.py": "a87c11a3badf35f9e0e41bd894b410786b456c1be8c5d5661a08423caa18e469",
    "katalog_gempa_v2.tsv": "7c92b9e9fba06a04b436c39956ba8ee7e7615fdbda9370d7a768e0f893dd77a7",
}
SCHEMA = pa.schema([("id", pa.large_string()), ("t", pa.int64())] +
                   [(c, pa.float64()) for c in ["lat", "lon", "depth", "mag"]])


def check(path):
    if sha256(path.read_bytes()).hexdigest() != PINS[path.name]:
        raise ValueError(f"Checksum mismatch for {path}")


def main():
    for name in ["bmkg_html.sqlite", "extract_tsv.py"]:
        path = BASE / name
        if not path.exists():
            with urlopen(URL + name, timeout=120) as r:
                path.write_bytes(r.read())
        check(path)
    catalog = BASE / "katalog_gempa_v2.tsv"
    if not catalog.exists():
        env = os.environ.copy()
        env["PYTHONPATH"] = str(BASE / ".deps") + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, "extract_tsv.py"], cwd=BASE, env=env, check=True)
    check(catalog)
    with sqlite3.connect(f"file:{BASE / 'bmkg_html.sqlite'}?mode=ro", uri=True) as db:
        dates = pd.read_sql_query("SELECT date, status FROM days ORDER BY date", db)
    dates.loc[dates.date.between("2008-11-01", "2025-12-31")].to_csv(
        BASE / "coverage.csv", index=False)
    cols = ["eventID", "datetime", "latitude", "longitude", "depth", "magnitude"]
    x = pd.read_csv(catalog, sep="\t", usecols=cols, float_precision="round_trip")
    dt = pd.to_datetime(x.datetime, format="ISO8601", utc=True)
    x["id"] = "bmkg:" + x.eventID
    x["t"] = dt.astype("datetime64[ms, UTC]").astype("int64")
    x = x.rename(columns={"latitude": "lat", "longitude": "lon", "magnitude": "mag"})
    valid = x.mag.ge(2.95) & x.depth.between(-5, 700)
    for key, start, end in [("train", "2000-01-01", "2017-01-01"),
                            ("test", "2017-01-01", "2026-01-01")]:
        frame = x.loc[valid & (dt >= start) & (dt < end), SCHEMA.names].copy()
        frame = frame.sort_values(["t", "id"], ignore_index=True)
        assert frame.id.is_unique and frame.notna().all().all()
        out = BASE / f"{key}.parquet"
        pq.write_table(pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False), out)
        assert pq.read_schema(out).equals(SCHEMA)
        print(key, len(frame), sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
