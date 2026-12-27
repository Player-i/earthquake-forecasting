"""Offline checks of metadata-only deadline screening."""
from datetime import datetime, timedelta, timezone

import pytest

from . import preflight as p


def test_april_gap():
    utc = timezone.utc
    after = datetime(2026, 4, 19, 23, 0, 2, tzinfo=utc)
    before = after - timedelta(days=4)
    chain = [(after, "611dbea673c0ed0ea9fa0fb243ea445466e7bf73"),
             (before, "fa4a26d13862e6100a9620bb1369f635c5cda94d")]
    chain.extend((before-timedelta(days=i), str(i)) for i in range(1, 50))
    result = p.check(chain)
    assert (result["elapsed"], result["pending"]) == (7, 39)
    gap, = result["stale"]
    assert gap["week"] == "2026-03-15"
    assert gap["age_seconds"] == 262798
    assert gap["prior"] == chain[1][1]
    assert gap["next_commit"] == chain[0][1]


def test_boundary_and_incomplete_history():
    first = next(p.windows()).deadline
    assert not p.check([(first, "at"), (first-p.LIMIT, "old")])["stale"]
    stale = p.check([(first, "at"), (first-p.LIMIT-timedelta(seconds=1), "old")])
    assert stale["stale"][0]["prior"] == "old"
    with pytest.raises(ValueError, match="Missing history"):
        p.check([(first, "at")])
    with pytest.raises(ValueError, match="Ambiguous"):
        p.check([(first, "one"), (first, "two"), (first-p.LIMIT, "old")])


def test_broken_chain(monkeypatch):
    monkeypatch.setattr(p, "check_output", lambda *a, **kw: f"{p.TIP} 2 x\ny 1 z")
    with pytest.raises(ValueError, match="Broken"):
        p.history("unused")
