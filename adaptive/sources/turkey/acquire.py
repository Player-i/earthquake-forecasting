"""Rebuild both KOERI-format regional files from pinned public raw mirrors."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = ("https://raw.githubusercontent.com/fyozerdem/tr-earthquake-data-cleaning-and-analysis/"
        "e48773d47c5317a4758edb23fe189ba0aa8a8ca8/")
HASHES = (
    "1160f5099ed1f9d912a306141f526bf0006f8c105aaad256c9b478ec3fe0774e",
    "6d33ccfdbe9842b48223c62931e9993cacf043194bcffdc34e1a0124dbae8698",
    "42c3c8be4da233f1df8ae240e292d24df144109ce7e7edc63e8bb666b3eeb848",
    "cab32531339c6d9fc930e1e2338134887fe7a2b7bf97c161dcf9c257565d8a9d",
    "d1b2ec357b96e5b476493d1fedaae06bae58d54b9584e6ff49188f264b0770aa",
)
REFERENCE = ("https://raw.githubusercontent.com/fatihilhan42/Turkey_Earthquake_Analysis_1915-2021_Python/"
             "32839c90c86103611d0882c557fc19023e7d0f63/turkey_earthquakes(1915-2021).csv")
REF_HASH = "302b4d3ae103415adda9b19e9769200e18fcea10cebe75ea254b77d0aacd354c"
DATES = ("2000.01.01", "2017.01.01", "2025.01.01")
DATESRC, TIMESRC = "Olus tarihi", "Olus zamani"
FLOATS = {"Enlem": "lat", "Boylam": "lon", "Der(km)": "depth", "xM": "mag"}
KEY = [DATESRC, TIMESRC, *FLOATS, "Tip"]


def fetch(url: str, filename: str, digest: str) -> io.BytesIO:
    path = HERE / "raw" / filename
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as result:
            content = result.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Source SHA-256 mismatch in {filename}")
    if not path.exists():
        path.write_bytes(content)
    return io.BytesIO(content)


def subset(frame: pd.DataFrame, start: str, stop: str) -> pd.DataFrame:
    d = frame.loc[frame[DATESRC].between(start, stop, inclusive="left")]
    return d.loc[d["Tip"].eq("Ke") & d["xM"].ge(2.95)
                 & d["Der(km)"].between(-5, 700) & d["Enlem"].between(35, 42)
                 & d["Boylam"].between(26, 45)].drop_duplicates(KEY).copy()


def check_training(train: pd.DataFrame) -> None:
    ref = pd.read_csv(fetch(REFERENCE, "reference.csv", REF_HASH), sep=";", encoding="cp1254",
                      low_memory=False).rename(columns={"Derinlik": "Der(km)"})
    ref = subset(ref, *DATES[:2])
    for n, expected in ((4, 6575), (7, 6570)):
        k = KEY[:n]
        count = len(train[k].drop_duplicates().merge(ref[k].drop_duplicates(), on=k))
        if count != expected or len(ref) != 6575:
            raise ValueError("KOERI training provenance cross-check failed")
        print(f"Training matches on {', '.join(k)}: {count}/{len(ref)}")


def prepare(events: pd.DataFrame) -> pd.DataFrame:
    clock = pd.to_datetime(events[DATESRC] + " " + events[TIMESRC],
                           format="%Y.%m.%d %H:%M:%S.%f", utc=True)
    out = events[list(FLOATS)].rename(columns=FLOATS).astype("float64")
    out["t"] = clock.dt.as_unit("ms").astype("int64")
    out["id"] = "koeri:" + events["Deprem Kodu"].astype("str")
    if not out["id"].is_unique:
        raise ValueError("Distinct earthquake rows share a source event code")
    return out[["id", "t", "lat", "lon", "depth", "mag"]].sort_values(
        ["t", "id"], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-training", action="store_true",
                        help="Also cross-check a second KOERI mirror, using training rows only.")
    args = parser.parse_args()
    parts = []
    for i, digest in enumerate(HASHES, 1):
        filename = f"data{i}.txt"
        parts.append(pd.read_csv(fetch(BASE + filename, filename, digest), sep="\t",
                                 encoding="cp1254", usecols=KEY + ["Deprem Kodu"],
                                 dtype={"Deprem Kodu": "string"}, low_memory=False))
    catalog = pd.concat(parts, ignore_index=True)
    for name, start, stop in zip(("train", "test"), DATES, DATES[1:]):
        events = subset(catalog, start, stop)
        if name == "train" and args.verify_training:
            check_training(events)
        prepared = prepare(events)
        prepared.to_parquet(HERE / f"{name}.parquet", index=False, compression="zstd")
        if name == "train":
            print(f"Wrote {len(prepared)} training rows")


if __name__ == "__main__":
    main()
