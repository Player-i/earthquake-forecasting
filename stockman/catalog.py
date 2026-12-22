"""Pinned SCEDC inputs on the EarthquakeNPP region and clock.

The benchmark ends on 2020-01-01 (exclusive). Later SCEDC revisions are an
optional retrospective extension. No annual files are read for benchmark runs.
"""
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1981-01-01")
NPP_END = pd.Timestamp("2020-01-01")
FINAL_END = pd.Timestamp("2026-12-01")
NPP_REV = "26d18048e1ca8ff2b02c7016b993de48ed0760f5"
NPP_SHA = "6893ee79594672caf5a0629e59804b01e29177cd0f369a0aeb007a44962bb2b8"
NPP_FILE = "Datasets/SCEDC/SCEDC_catalog.csv"
# Same annual SCEDC snapshots as forecast_v527.catalog on revision 036ca0b.
ANNUAL = {
    2020: ("f9f62c390dd8119340af1b929ebc3f4f131d1f30", "af5ca0450775bc2cda023d2d3ab58d7e4ac7382a15844eb91e9624df13c17ed6"),
    2021: ("ccb0f9aa943f10fad6d78e8b7e33b45c0603a158", "101748ed6daa1fdb5ef6b931346878eeb1973d1dcbe681556d75f709ec115e44"),
    2022: ("c59d0e93818dd5a5ce649466d78c71bbb23c09eb", "fca45e5c3e8df6dbe05f33d38b00ed688f896af9b32ece42dd3514860694a144"),
    2023: ("6c87be10cfada1d2d5550d3b264a3d4f517d7fc8", "f45e9a377586646c5f8d9455a3b1f5d6793339019e9761db3671c95ddbd4130c"),
    2024: ("b4e210dc5639cc413ad78937bc592925bfa8edbf", "31d48de01cfa91f21fd3f8d8489a7b65074dc1488b36df8d297b1e533ccfd1d6"),
    2025: ("ea85d6ca65a5b965cc42ba8b99446d033eeca05d", "96c251d0b6275a3d72ffc1326baeafbff0b99d9d8d4c01e88c79690bd2202d03"),
    2026: ("a76218b6a65c40e682ef8eeee6795613cc9358a6", "558866798e2ad77cc99b23cb2f45a6491977e72a8d4e8ca23c17642e3004db1c"),
}


def day(date):
    """UTC calendar instant in days since the start of the auxiliary history."""
    return (pd.Timestamp(date) - EPOCH) / pd.Timedelta(days=1)


def source(path, remote, digest):
    if not path.exists():
        url = "https://raw.githubusercontent.com/" + remote
        data = subprocess.check_output(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                                        "--max-time", "120", url])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong downloaded revision of {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong catalog revision at {path}")
    return path


def benchmark(work):
    path = work / ".cache/forecast_v4/npp_bench/repo" / NPP_FILE
    if not path.exists():
        path = work / "stockman" / path.name
    f = pd.read_csv(source(path, f"ss15859/EarthquakeNPP/{NPP_REV}/{NPP_FILE}", NPP_SHA),
                    dtype={"index": str})
    # Undo upstream duplicate-location jitter in file order before any filtering.
    # This removes a signal that would otherwise depend on future duplicates.
    coords = ["longitude", "latitude"]
    xy = f[coords].to_numpy(copy=True)
    moved = (np.abs(xy - xy.round(3)) > 1e-11).any(axis=1)
    offsets = np.random.RandomState(42).uniform(-.0025, .0025, (23685, 2))
    original = xy[moved] - offsets
    np.testing.assert_allclose(original, original.round(3), atol=1e-11, rtol=0)
    xy[moved] = original.round(3)
    np.testing.assert_array_equal(pd.DataFrame(xy).duplicated(keep=False), moved)
    f[coords] = xy
    f["time"] = pd.to_datetime(f.time, format="mixed").dt.round("ms")
    return f.rename(columns={"index": "eid", "latitude": "la", "longitude": "lo", "magnitude": "m"})


def annual(work, year):
    rev, digest = ANNUAL[year]
    path = source(work / "stockman" / f"{year}.catalog",
                  f"SCEDC/SCEDC-catalogs/{rev}/SCEC_DC/{year}.catalog", digest)
    f = pd.read_csv(path, comment="#", sep=r"\s+", dtype={"eid": str}, keep_default_na=False,
                    names="date clock kind area m scale la lo depth quality eid nph ngrm".split())
    f = f[(f.kind == "eq") & (f.area == "l")].copy()
    f["time"] = pd.to_datetime(f.date + " " + f.clock, format="%Y/%m/%d %H:%M:%S.%f").dt.round("ms")
    if not (f.time.dt.year == year).all():
        raise ValueError(f"Unexpected year in {path}")
    return f


def load(end="2020-01-01"):
    """Return M2+ local earthquakes strictly before end, using rounded marks."""
    end = pd.Timestamp(end)
    if not EPOCH < end <= FINAL_END:
        raise ValueError("SCEDC coverage is 1981-01-01 to 2026-12-01 exclusive")
    work = Path(os.environ.get("QUAKE_WORKDIR", Path.home() / "quake-work"))
    old = benchmark(work)
    cols = ["time", "la", "lo", "m", "eid"]
    chunks = [old.loc[old.time < min(end, NPP_END), cols]]
    for year in ANNUAL:
        if pd.Timestamp(year, 1, 1) < end:
            chunks.append(annual(work, year)[cols])
    f = pd.concat(chunks, ignore_index=True)
    # The benchmark SCEDC file starts at raw M2.00. Keep the same floor later.
    keep = (f.time.between(EPOCH, end, inclusive="left") & f.la.between(32, 37)
            & f.lo.between(-122, -114) & (f.m >= 2))
    f = f[keep].copy()
    f["m"] = np.floor(f.m / .1 + .5) * .1
    f["t"] = (f.time - EPOCH) / pd.Timedelta(days=1)
    if not f.eid.is_unique:
        raise ValueError("Duplicate SCEDC event ID")
    return f[["t", "la", "lo", "m", "eid"]].sort_values(
        ["t", "m", "la", "lo", "eid"], ignore_index=True)
