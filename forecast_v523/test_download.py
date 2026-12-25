"""Offline checks for paired USGS product retrieval."""
import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import download as dl


def test_download_and_reuse(tmp_path, monkeypatch):
    cohort = tmp_path / "cohort.csv"
    cohort.write_text("vid,code,source,update_time\na/1733136236438,a,us,1733136236438\n")
    cache = tmp_path / "cache"
    results = tmp_path / "products.csv"
    data = {"forecast": b'{"forecast":[]}', "forecast_data": b'{"mainshock":{}}'}

    def mock(cmd, **kwargs):
        assert cmd[-1].startswith("https://earthquake.usgs.gov/product/oaf/a/us/1733136236438/")
        Path(cmd[cmd.index("-o")+1]).write_bytes(data[Path(cmd[-1]).stem])
        return SimpleNamespace(returncode=0, stdout="200")

    monkeypatch.setattr(dl.subprocess, "run", mock)
    dl.download(cohort, cache, results)
    with results.open() as f:
        row, = csv.DictReader(f)
    for kind, contents in data.items():
        assert row[kind + "_sha256"] == sha256(contents).hexdigest()
        assert not row[kind + "_error"]
    monkeypatch.setattr(dl.subprocess, "run", lambda *a, **k: pytest.fail("unexpected refetch"))
    repeat = tmp_path / "repeat.csv"
    dl.download(cohort, cache, repeat)
    assert results.read_bytes() == repeat.read_bytes()


def test_reject_invalid_products(tmp_path, monkeypatch):
    record = dict(code="xyz", source="us", update_time="1733136236438")
    def mock(cmd, **kwargs):
        Path(cmd[cmd.index("-o")+1]).write_bytes(b"bad data")
        return SimpleNamespace(returncode=0, stdout="200")
    monkeypatch.setattr(dl.subprocess, "run", mock)
    assert dl.fetch(record, "forecast_data", tmp_path) == ("", "invalid_product")
    assert not list(tmp_path.rglob("*.json"))
