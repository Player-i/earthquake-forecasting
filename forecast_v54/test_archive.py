"""Exercise the exact issue calendar and synthetic release boundaries offline."""
from hashlib import sha256
from io import BytesIO

import pandas as pd
import pytest

from forecast_v54 import archive


def test_frozen_schedule():
    bg, rows = archive._manifest("background.csv"), archive._manifest("releases.csv")
    archive._check(bg, rows)
    assert len(rows) == 153 and rows[87]["issue"] == "2023-02-06"
    assert "2018-11-06" not in archive.ISSUES
    with pytest.raises(ValueError, match="repeated"):
        archive._check(bg, [rows[1], *rows[1:]])
    with pytest.raises(ValueError, match="repeated"):
        archive._check(bg, [dict(rows[0], commit=rows[1]["commit"]), *rows[1:]])
    for invalid in ("2018-02-04T11:59:59Z", "2018-02-06T00:00:00Z", "2018-02-05T06:00:00"):
        with pytest.raises(ValueError, match="stale"):
            archive._check(bg, [dict(rows[0], utc=invalid), *rows[1:]])
    with pytest.raises(ValueError, match="annual"):
        archive._check([dict(bg[0], utc="2018-02-01T00:00:00Z")], rows)
    with pytest.raises(ValueError, match="reference"):
        archive._check(bg, [dict(rows[0], revision=rows[1]["commit"]), *rows[1:]])


def test_catalog_cache_and_id_validation(tmp_path, monkeypatch):
    event = b"2022/03/05 01:23:45.67 eq l 1.10 l 31.2 -111.5  5.1 0.75 001 9 0\n"
    raw = event + event.replace(b"eq l", b"eq r").replace(b"001 ", b"002 ")
    monkeypatch.setattr(archive, "urlopen", lambda *a, **kw: BytesIO(raw))
    data = archive._catalog(tmp_path, 2022, "sample", sha256(raw).hexdigest())
    assert list(data.eid) == ["001"] and list(data.quality) == ["0.75"]
    assert data.nph.iloc[0] == 9 and data.mag.iloc[0] == 1.1
    path = tmp_path / "sample-2022.catalog"
    assert path.read_bytes() == raw
    path.write_bytes(raw + event)
    with pytest.raises(ValueError, match="checksum"):
        archive._catalog(tmp_path, 2022, "sample", sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="duplicate"):
        archive._catalog(tmp_path, 2022, "sample", sha256(raw + event).hexdigest())


def test_release_boundaries_and_blind_test_history(tmp_path, monkeypatch):
    issues = ["2018-02-06", "2023-02-06"]
    bg = archive._manifest("background.csv")
    rows = [r for r in archive._manifest("releases.csv") if r["issue"] in issues]
    monkeypatch.setattr(archive, "ISSUES", issues)
    monkeypatch.setattr(archive, "_manifest", lambda name: bg if name == "background.csv" else rows)

    def catalog(folder, year, commit, digest):
        row = rows[int(year == 2023)]
        issue = pd.Timestamp(f"{year}-02-06", tz="UTC")
        cutoff = pd.Timestamp(row["utc"])
        tick = pd.Timedelta(milliseconds=10)
        times = [issue - 30*archive.DAY - tick, issue - 30*archive.DAY, cutoff - tick,
                 cutoff, issue - tick, issue, issue + archive.DAY - tick, issue + archive.DAY,
                 issue + 7*archive.DAY - tick, issue + 7*archive.DAY]
        prefix = "r" if commit == row["revision"] else "e"
        return pd.DataFrame(dict(origin=times, eid=[prefix + str(i) for i in range(len(times))]))

    monkeypatch.setattr(archive, "_catalog", catalog)
    _, train, test = archive.load(tmp_path)
    assert list(train[0].later.eid) == ["r1", "r2"] and test[0].later is None
    for release in (train[0], test[0]):
        assert list(release.early.eid) == ["e1", "e2"]
        assert release.early.age.iloc[0] == 30.
        assert list(release.targets.eid) == ["r5", "r6", "r7", "r8"]
        assert list(release.targets.day) == [0, 0, 1, 6]
        assert release.targets.age.iloc[0] == 0.
