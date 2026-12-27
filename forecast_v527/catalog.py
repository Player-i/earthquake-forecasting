"""Rebuild the exact, revised SCEDC M2+ evaluation input. Only write outside the repository."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://raw.githubusercontent.com/"
NPP = "ss15859/EarthquakeNPP/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Datasets/SCEDC/SCEDC_catalog.csv"
NPP_SHA = "6893ee79594672caf5a0629e59804b01e29177cd0f369a0aeb007a44962bb2b8"
ANNUAL_SHA = "7a94ded1fc73aad8c9836f7ea144fd8926c51b7a6c2f19ae9ef157a889a3ca85"
LAST = ("a76218b6a65c40e682ef8eeee6795613cc9358a6",
        "558866798e2ad77cc99b23cb2f45a6491977e72a8d4e8ca23c17642e3004db1c")
MICRO_SHA = "821adface44e59f2052a30897c1c7c201157906ff565ffad85e84a9972601f69"
OUTPUT_SHA = "7a3a7a6c927c5ea5e19c7a0fbdefd4473a6a2970a31ae11bf4b0ea9ec65ced67"
EDGES = [0, 1461, 12053, 14244, 16436, 16770]
COUNTS = {2.: [12373, 104917, 13062, 8051, 1108],
          2.5: [4788, 38433, 5464, 3074, 432],
          3.: [1272, 11154, 2063, 1050, 169]}


def require_hash(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong catalog revision: {path}")
    return path


def source(cache, remote, digest):
    path = cache / Path(remote).name
    if not path.exists():
        raw = subprocess.check_output(["curl", "-fsSL", "--proto", "=https", "--max-time",
                                       "120", "--retry", "2", SOURCE + remote])
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Wrong download digest")
        with path.open("xb") as f:
            f.write(raw)
    return require_hash(path, digest)


def annual():
    path = require_hash(ROOT / "forecast_v54/releases.csv", ANNUAL_SHA)
    with path.open(newline="") as stream:
        years = {int(r["issue"][:4]):(r["revision"],r["revision_sha256"])
                 for r in csv.DictReader(stream)}
    years[2026] = LAST
    return {year:years[year] for year in range(2020, 2027)}


def rebuild(cache):
    old = pd.read_csv(source(cache, NPP, NPP_SHA), dtype={"index":str})
    # In this vintage only duplicated sites have off-grid coordinates.
    coords = ["longitude", "latitude"]
    xy = old[coords].to_numpy(copy=True)
    moved = (np.abs(xy - xy.round(3)) > 1e-11).any(axis=1)
    offsets = np.random.RandomState(42).uniform(-.0025, .0025, (23685, 2))
    original = xy[moved] - offsets
    np.testing.assert_allclose(original, original.round(3), rtol=0, atol=1e-11)
    xy[moved] = original.round(3)
    np.testing.assert_array_equal(pd.DataFrame(xy).duplicated(keep=False), moved)
    old[coords] = xy
    old["time"] = pd.to_datetime(old.time, format="mixed").dt.round("ms")
    old = old.rename(columns={"index":"eid","latitude":"la","longitude":"lo","magnitude":"m"})
    old["depth"] = np.nan
    columns = ["time","la","lo","m","depth","eid"]
    parts = [old.loc[old.time < "2020-01-01", columns]]
    for year,(rev,digest) in annual().items():
        path = source(cache, f"SCEDC/SCEDC-catalogs/{rev}/SCEC_DC/{year}.catalog", digest)
        d = pd.read_csv(path, comment="#", sep=r"\s+", dtype={"eid":str}, keep_default_na=False,
                        names="date clock kind area m scale la lo depth quality eid nph ngrm".split())
        d = d[(d.kind == "eq") & (d.area == "l")].copy()
        d["time"] = pd.to_datetime(d.date+" "+d.clock, format="%Y/%m/%d %H:%M:%S.%f").dt.round("ms")
        if not (d.time.dt.year == year).all():
            raise ValueError("Year mismatch")
        parts.append(d[columns])
    result = pd.concat(parts, ignore_index=True)
    result["t"] = (result.time - pd.Timestamp("1981-01-01")) / pd.Timedelta(days=1)
    keep = (result.la.between(32,37) & result.lo.between(-122,-114)
            & result.t.between(0,16770,inclusive="left") & (result.m>=2))
    return result.loc[keep, ["t","la","lo","m","depth","eid"]].sort_values(
        ["t","m","la","lo","eid"]).reset_index(drop=True)


def export(directory, micro=None):
    directory = Path(directory).resolve()
    if directory == ROOT or ROOT in directory.parents:
        raise ValueError("Use a scratch directory outside the repository")
    directory.mkdir(parents=True, exist_ok=True)
    if micro is None:
        cache = directory / "inputs"
        cache.mkdir(exist_ok=True)
        data = rebuild(cache)
    else:
        data = pd.read_csv(require_hash(micro, MICRO_SHA), dtype={"eid":str}, float_precision="round_trip")
        data = data[data.m>=2]
    if not data.eid.is_unique or not data.t.is_monotonic_increasing:
        raise ValueError("Duplicate IDs or bad chronology")
    rounded = np.floor(data.m/.1+.5)*.1
    for threshold,want in COUNTS.items():
        np.testing.assert_array_equal(np.histogram(data.t[rounded>=threshold], EDGES)[0], want)
    payload = data.to_csv(index=False,lineterminator="\n").encode()
    if sha256(payload).hexdigest() != OUTPUT_SHA:
        raise ValueError("Output differs from the frozen micro input")
    dest = directory / "events.csv"
    with dest.open("xb") as stream:
        stream.write(payload)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--micro", type=Path, help="Optional frozen ten/micro/catalog.csv.gz")
    args = parser.parse_args()
    print(export(args.directory, args.micro))
