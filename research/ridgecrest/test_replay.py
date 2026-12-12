"""Offline checks using toy reports. Run python -m pytest research/ridgecrest."""
from datetime import date

import numpy as np
import pytest

from research.ridgecrest import replay


def test_reporting_grid_and_date():
    lines = [
        "2019/07/04 01:00:00.00 eq l 3.0 l 35.400 -118.100 4 A 10 3 0",
        "2019/07/04 01:00:01.00 eq l 3.0 l 36.200 -117.200 4 B 11 3 0",
        "2019/07/04 01:00:01.00 eq l 3.0 l 35.400 -117.100 4 B 12 3 0",
        "2019/07/04 01:00:02.00 eq l 2.9 l 35.400 -118.100 4 B 13 3 0",
        "2019/07/04 01:00:03.00 qb l 3.1 l 35.400 -118.100 4 B 14 3 0",
        "2019/07/05 01:00:04.00 eq l 3.1 l 35.400 -118.100 4 B 15 3 0",
    ]
    day = date(2019, 7, 4)
    assert list(replay.select(lines, day, 3)) == ["10"]
    with pytest.raises(ValueError, match="Duplicate"):
        replay.select(lines + [lines[0]], day)


def test_mass_at_corner_and_interior(monkeypatch):
    monkeypatch.setattr(replay, "HIGH", replay.LOW + [0.003, 0.004])
    monkeypatch.setattr(replay, "CELLS", 12)
    grid = replay.LOW + np.indices((3, 4)).reshape(2, -1).T * replay.STEP
    for w in (0.04, 1, 2, 5):
        p = replay.cell_mass(grid[[0, 5, -1]], grid, w, [1, 0.5, 0.25])
        assert p.min() >= 0.05 / 12
        assert p.sum() == pytest.approx(1., abs=1e-11)


def test_decomposition_and_thresholds():
    old = {"a": (35.8, -117.6, 2.8, "A"), "b": (35.7, -117.7, 3.2, "A")}
    new = {"a": (35.81, -117.6, 3.1, "C"), "c": (35.9, -117.7, 3.2, "B")}
    stats = replay.counts("toy", old, new, ["a"])
    assert stats["median_km"] == pytest.approx(1.11195, abs=1e-5)
    assert stats["crossed_up"] == stats["added_m3"] == stats["lost_m3"] == 1
    target = np.array([[35.81, -117.6], [35.85, -117.71]])
    d = replay.compare(old, new, target, ["a"], 2)
    np.testing.assert_allclose(d["quality"], 0.)
    np.testing.assert_allclose(d["drop_old_only"] + d["coordinates"] + d["add_new_only"],
                               d["all_revisions"], atol=1e-13)
    assert d["coordinates"][0] > 0
    identical = replay.compare(old, old, target, list(old), 2)
    for diff in identical.values():
        np.testing.assert_allclose(diff, 0.)


def test_reject_corrupt_cache(tmp_path):
    (tmp_path / "sample.catalog").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unexpected"):
        replay.catalog(tmp_path, {"commit": "sample", "blob": "0" * 40})
