"""Cross-year release and frozen-state regression checks."""
from datetime import datetime
from hashlib import sha256
import json

import pytest

from . import releases, independent, report


def test_no_leap_across_january():
    rows = releases.schedule()
    assert len(rows) == 56
    for r in rows:
        year = int(r["panel"])
        issue, cutoff, stamp = [datetime.fromisoformat(r[k]) for k in ["issue", "cutoff", "utc"]]
        assert issue.weekday() == 6
        assert cutoff.date() == issue.date() + releases.DAY * {"early":-1, "late":0, "label":35}[r["side"]]
        assert 0*releases.DAY < cutoff-stamp <= 1.5*releases.DAY
        files = [s for s in rows if (s["issue"], s["side"]) == (r["issue"], r["side"])]
        assert [int(s["year"]) for s in files] == list(range(year, cutoff.year+1))
        assert len({s["tree"] for s in files}) == 1


def test_future_and_changed_input(tmp_path):
    from .run import load
    raw = b"2024/12/29 00:00:00.00 eq l 3.0 l 35.0 -118.0 4 A 1234 5 8\n### Number of rows returned: 1\n"
    row = dict(releases.schedule()[0], sha256=sha256(raw).hexdigest())
    path = tmp_path / (row["commit"]+"-2024.catalog")
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Future origin"):
        load(tmp_path, [row])
    path.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="Changed archive"):
        load(tmp_path, [row])


def test_reject_feedback_drift():
    from .run import verify
    prior = json.loads((independent.RESULTS / "v5.15/run.json").read_text())
    bundle = prior["annual_state"], prior["fits"]
    verify(2024, bundle)
    bundle[0]["q"]["v510"] += 1
    with pytest.raises(AssertionError):
        verify(2024, bundle)


def test_replay_winter_results():
    independent.audit()
    assert len(report.report()) == 27
    weeks = independent.read(report.DEST / "weeks.csv")
    for w in weeks:
        epoch = datetime(int(w["issue"][:4]) - int(w["issue"][5:7] == "01"), 1, 1)
        stamp = datetime.fromisoformat(w["snapshot"]).replace(tzinfo=None)
        assert int(w["closed_blocks"]) == (stamp - epoch).days // 30
        assert int(w["controls"]) == max(1, round(128*float(w["regional_exposure"])))
    weeks[0]["snapshot"] = weeks[1]["snapshot"]
    with pytest.raises(ValueError, match="Unavailable history"):
        independent.validate(weeks)
