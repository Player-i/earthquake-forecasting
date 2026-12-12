"""Convert Nevada Geodetic Laboratory 5-minute .kenv files into one memory-mapped grid.

Parse the text once; afterwards any 48-hour window is a slice of a binary array.

.kenv columns (NGL README_kenv.txt), 1-based:
    1 site   2 sec-J2000   3 MJD   4 year   5 month   6 day   7 day-of-year   8 seconds of GPS day
    9-11  east/north/up from the station's reference position (m)
    12-14 east/north/up from the DAILY MEAN position (m)
    15-17 sigmas (m)

Use columns 9-10. Columns 12-14 are referenced to the mean of each GPS day, and on the
day of an earthquake that mean includes positions after the quake, so they would leak
post-event information into pre-event epochs.

Times: kenv epochs are in GPS time. Earthquake catalogs are in UTC. GPS - UTC was 13 s in
2000 and has been 18 s since 2017. utc_to_epoch() handles this when placing a window end.
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DT = 300                                         # seconds per epoch
_J2000 = dt.datetime(2000, 1, 1, 12, 0, 0)       # kenv sec-J2000 origin (GPS time)
# GPS - UTC in seconds, valid from each UTC date (leap seconds since 1999)
_LEAPS = [(dt.datetime(1999, 1, 1), 13), (dt.datetime(2006, 1, 1), 14), (dt.datetime(2009, 1, 1), 15),
          (dt.datetime(2012, 7, 1), 16), (dt.datetime(2015, 7, 1), 17), (dt.datetime(2017, 1, 1), 18)]


def gps_minus_utc(t_utc: dt.datetime) -> int:
    off = _LEAPS[0][1]
    for start, value in _LEAPS:
        if t_utc >= start:
            off = value
    return off


def utc_to_gps_sec(t_utc: dt.datetime) -> float:
    """UTC datetime -> GPS seconds since 2000-01-01 12:00:00 (the kenv time scale)."""
    return (t_utc - _J2000).total_seconds() + gps_minus_utc(t_utc)


def utc_to_epoch(t_utc: dt.datetime, t0_gps_sec: float) -> int:
    """Window end index for an earthquake: the first grid epoch at or after the origin time.
    The window [end - 576, end) then holds only epochs strictly before the quake."""
    return int(np.ceil((utc_to_gps_sec(t_utc) - t0_gps_sec) / DT))


def _strip_header(text: str) -> str:
    """Drop the header line that starts each file (it begins with 'site')."""
    text = text.lstrip()
    if text.startswith("site"):
        nl = text.find("\n")
        return "" if nl < 0 else text[nl + 1:]
    return text


def _read_text(path) -> str:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return _strip_header(f.read())
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if not n.endswith("/"))
            return "\n".join(_strip_header(z.read(n).decode()) for n in names)
    return _strip_header(path.read_text())


def read_kenv(paths) -> pd.DataFrame:
    """Parse one or more .kenv files (plain, .gz or .zip) for ONE station.

    Returns columns: t (GPS seconds since J2000, from the calendar columns), east, north,
    up (columns 9-11), sig_e, sig_n, sig_u, and t_file (column 2, for cross-checking).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    text = "\n".join(t for t in (_read_text(p) for p in paths) if t.strip())
    cols = ["t", "east", "north", "up", "sig_e", "sig_n", "sig_u", "t_file"]
    if not text.strip():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None,
                     usecols=[1, 3, 6, 7, 8, 9, 10, 14, 15, 16], engine="c")
    df.columns = ["t_file", "year", "doy", "sday", "east", "north", "up", "sig_e", "sig_n", "sig_u"]
    years = df["year"].to_numpy()
    jan1 = {y: (dt.datetime(int(y), 1, 1) - _J2000).total_seconds() for y in np.unique(years)}
    df["t"] = np.vectorize(jan1.get)(years) + (df["doy"].to_numpy() - 1) * 86400.0 + df["sday"].to_numpy()
    return df[cols]


def build_grid(station_files: dict, start_utc: dt.datetime, n_epochs: int, out_dir,
               dtype=np.float32, check_time=True):
    """Write U.npy (n_stations, n_epochs, 2) east/north on a 5-minute GPS-time grid.

    station_files: {"SSSS": [files...], ...}. Missing epochs stay NaN.
    Returns (U as a read-only memmap, metadata dict). Metadata is also saved as grid.json.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = utc_to_gps_sec(start_utc)
    t0 = np.ceil(t0 / DT) * DT                         # align the grid to whole 5-minute epochs
    stations = sorted(station_files)
    U = np.lib.format.open_memmap(out_dir / "U.npy", mode="w+", dtype=dtype,
                                  shape=(len(stations), n_epochs, 2))
    report = {}
    for i, site in enumerate(stations):
        U[i] = np.nan
        df = read_kenv(station_files[site])
        if df.empty:
            report[site] = {"epochs": 0}
            continue
        idx = (df["t"].to_numpy() - t0) / DT
        k = np.rint(idx).astype(np.int64)
        ok = (np.abs(idx - k) < 1e-3) & (k >= 0) & (k < n_epochs)
        U[i, k[ok], 0] = df["east"].to_numpy()[ok]
        U[i, k[ok], 1] = df["north"].to_numpy()[ok]
        info = {"epochs": int(ok.sum()), "off_grid": int((np.abs(idx - k) >= 1e-3).sum())}
        if check_time:
            info["sec_j2000_minus_calendar_s"] = float(np.median(df["t_file"] - df["t"]))
        report[site] = info
    U.flush()
    meta = {"stations": stations, "t0_gps_sec_j2000": float(t0), "dt_s": DT, "n_epochs": n_epochs,
            "start_utc": start_utc.isoformat(), "columns": "east, north from reference (kenv 9-10)",
            "per_station": report}
    (out_dir / "grid.json").write_text(json.dumps(meta, indent=1))
    return np.load(out_dir / "U.npy", mmap_mode="r"), meta
