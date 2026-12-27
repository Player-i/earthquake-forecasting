from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import pytest

from . import checkpoint as c


def test_sealed_before_any_file_access(monkeypatch):
    assert c.FINAL == datetime(2027,4,18,tzinfo=timezone.utc)
    monkeypatch.setattr(c.subprocess, "run", lambda *a, **kw: pytest.fail("Early access"))
    assert c.status(c.FINAL-timedelta(microseconds=1), ".").startswith("Sealed")
    with pytest.raises(ValueError):
        c.status(datetime(2027,4,18), ".")


def test_require_both_files(monkeypatch):
    def command(args, **kwargs):
        return SimpleNamespace(returncode=int(args[-1].endswith(".csv")), stdout="blob")
    monkeypatch.setattr(c.subprocess, "run", command)
    assert "weeks.csv" in c.status(c.FINAL, ".")
