"""Round-trip test for the .kenv converter.   Run:  python -m tests.test_kenv"""
import datetime as dt
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from fastprecursor.kenv import DT, build_grid, utc_to_epoch, utc_to_gps_sec
from fastprecursor.synthetic import write_kenv


def test_round_trip():
    rng = np.random.default_rng(0)
    start = dt.datetime(2021, 3, 1)                       # UTC
    n_days, per_day = 5, 288
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files, truth = {}, {}
        t0 = np.ceil(utc_to_gps_sec(start) / DT) * DT
        for site in ("AAAA", "BBBB"):
            n = n_days * per_day
            sec = t0 + DT * np.arange(n)
            e, nn, u = rng.normal(0, 0.01, (3, n)) + np.array([[0.3], [-0.2], [0.05]])
            e[100:130] = np.nan                           # a gap
            truth[site] = np.stack([e, nn], 1)
            paths = []
            for d in range(n_days):
                sl = slice(d * per_day, (d + 1) * per_day)
                p = tmp / f"{site}.{d}.kenv"
                write_kenv(p, site, sec[sl], e[sl], nn[sl], u[sl])
                paths.append(p)
            if site == "BBBB":                            # also read from a zip archive
                zp = tmp / "BBBB.zip"
                with zipfile.ZipFile(zp, "w") as z:
                    for p in paths:
                        z.write(p, p.name)
                paths = [zp]
            files[site] = paths
        U, meta = build_grid(files, start, n_days * per_day, tmp / "grid")
        for i, site in enumerate(meta["stations"]):
            want = truth[site].copy()
            want[np.isnan(want).any(1)] = np.nan          # writer drops epochs with a NaN
            got = np.asarray(U[i], dtype=np.float64)
            assert np.array_equal(np.isnan(got), np.isnan(want)), site
            ok = ~np.isnan(want)
            assert np.abs(got[ok] - want[ok]).max() < 1e-6, site
            assert meta["per_station"][site]["sec_j2000_minus_calendar_s"] == 0.0


def test_utc_to_epoch():
    # GPS = UTC + 18 s in 2020. Midnight UTC is 00:00:18 GPS, so the grid starts at the next
    # whole epoch, 00:05:00 GPS (index 0), then 00:10:00 GPS (index 1), ...
    start = dt.datetime(2020, 1, 1)
    t0 = np.ceil(utc_to_gps_sec(start) / DT) * DT
    # 00:04:50 UTC = 00:05:08 GPS: the 00:05:00 epoch is before the quake, so the window
    # ends at index 1. 00:04:30 UTC = 00:04:48 GPS: nothing on the grid precedes it.
    assert utc_to_epoch(dt.datetime(2020, 1, 1, 0, 4, 50), t0) == 1
    assert utc_to_epoch(dt.datetime(2020, 1, 1, 0, 4, 30), t0) == 0


if __name__ == "__main__":
    test_round_trip()
    print("ok  test_round_trip")
    test_utc_to_epoch()
    print("ok  test_utc_to_epoch")
    print("all tests passed")
