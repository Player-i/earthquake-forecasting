"""Catalog checks are offline. Only the integration checks need cached data."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockman import catalog


def test_half_open_windows_precision_and_no_annual_reads(monkeypatch):
    fixture = pd.DataFrame({
        "time": pd.to_datetime(["1981-01-01", "1989-01-01", "1990-01-01",
                                "2005-01-01", "2020-01-01"]),
        "la": [32., 36., 38., 37., 34.],
        "lo": [-122., -114., -119., -119., -119.],
        "m": [2.95, 2.94, 3.5, 5., 4.],
        "eid": list("abcde"),
    })
    monkeypatch.setattr(catalog, "benchmark", lambda _: fixture)
    monkeypatch.setattr(catalog, "annual", lambda *_: pytest.fail("Read beyond benchmark"))
    d = catalog.load(end="2005-01-01")
    assert list(d.eid) == ["a", "b"]
    np.testing.assert_allclose(d.m, [3., 2.9])
    assert d.t.iloc[0] == 0
    assert list(catalog.load().eid) == ["a", "b", "d"]
    with pytest.raises(ValueError, match="coverage"):
        catalog.load("2026-12-02")


def test_rejects_wrong_cached_revision(tmp_path):
    f = tmp_path / "wrong.csv"
    f.write_bytes(b"not the pinned catalog")
    with pytest.raises(ValueError, match="revision"):
        catalog.source(f, "unused", catalog.NPP_SHA)


def cached_inputs(extended=False):
    root = Path(os.environ.get("QUAKE_WORKDIR", Path.home() / "quake-work"))
    original = root / ".cache/forecast_v4/npp_bench/repo" / catalog.NPP_FILE
    if not original.exists() and not (root / "stockman" / original.name).exists():
        pytest.skip("Pinned SCEDC file unavailable locally")
    if extended and not all((root / "stockman" / f"{y}.catalog").exists() for y in catalog.ANNUAL):
        pytest.skip("Annual files unavailable locally")


def test_official_split_counts_and_chronology():
    cached_inputs()
    d = catalog.load()
    assert d.t.is_monotonic_increasing and d.eid.is_unique
    np.testing.assert_array_equal(d[["la", "lo"]], d[["la", "lo"]].round(3))
    edges = [catalog.day(f"{year}-01-01") for year in [1981, 1985, 2005, 2014, 2020]]
    assert d.t.min() >= 0 and d.t.max() < edges[-1]
    for threshold, expected in [
        (2., [12373, 81433, 23484, 13062]), (2.5, [4788, 28416, 10017, 5464]),
        (3., [1272, 7698, 3456, 2063]), (4., [99, 722, 360, 195]),
    ]:
        np.testing.assert_array_equal(np.histogram(d.t[d.m >= threshold], edges)[0], expected)
    train = catalog.load("2005-01-01")
    pd.testing.assert_frame_equal(train, d[d.t < edges[2]])


def test_optional_extension_keeps_official_prefix():
    cached_inputs(extended=True)
    dates = ["2020-01-01", "2026-01-01", "2026-12-01"]
    edges = [catalog.day(x) for x in dates]
    d = catalog.load(end=dates[-1])
    assert d.t.max() < edges[-1]
    pd.testing.assert_frame_equal(catalog.load(), d[d.t < edges[0]])
    for threshold, expected in [(2., [8051, 1108]), (2.5, [3074, 432]),
                                (3., [1050, 169]), (4., [100, 18])]:
        np.testing.assert_array_equal(np.histogram(d.t[d.m >= threshold], edges)[0], expected)
