"""End-to-end checks with synthetic releases and a frozen parameter round trip."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_v54 import archive, confirmation, count_only, delay, metrics, replay, response


def fixture():
    early = pd.DataFrame(dict(eid=list("abc"), lat=[34., 34.1, 34.2], lon=-117.,
                              age=[10., 2., .5], mag=[2.7, 4.4, 1.5], nph=15, quality="C"))
    later = early.assign(lat=[34., 34.101, 34.24])
    targets = pd.DataFrame(dict(lat=[34.1, 34., 34.2, 34.1], lon=-117.,
                                mag=[3., 2.5, 2.2, 3.6], day=[0, 3, 5, 6]))
    return archive.Release("2022-02-06", early, later, targets)


def test_fixed_schedule_and_parameters(tmp_path):
    assert len(confirmation.schedule()) == 38
    assert len(count_only.schedule()) == 66
    path = Path(__file__).resolve().parents[1] / "results/v5.4/releases/calibration.json"
    error, added, tasks = confirmation.frozen(path)
    assert len(tasks) == 4
    assert error.pairs == 87
    assert added.shape == (2, 36)
    bad = tmp_path / "model.json"
    bad.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="original"):
        confirmation.frozen(bad)


def test_total_mass_does_not_depend_on_future_records():
    r = fixture()
    pairs = [(r.early, r.later)]
    error, added = response.fit(pairs), delay.fit(pairs)
    def build(record):
        return replay.window(record, r.early, error, added, replay.WIDTHS)

    train = build(r)
    empty = build(replace(r, targets=r.targets.iloc[:0], issue="2025-02-06", later=None))
    for w in replay.WIDTHS:
        for arm in replay.ARMS:
            original = train.curves[w][arm]
            np.testing.assert_array_equal(original.totals, empty.curves[w][arm].totals)
            np.testing.assert_array_equal(original.totals, train.curves[w]["base"].totals)
            assert np.all(np.diff(original.totals) < 0)
    config = replay.calibrate([train], 3., 7)
    for arm, rates in config["rates"].items():
        w = config["width"]
        total = rates["background"]*7 + rates["triggering"]*train.curves[w][arm].totals.sum()
        assert total == pytest.approx(2)
    test = build(replace(r, issue="2025-03-06", later=None))
    ledger, table = replay.score([empty, test], 3., 7, config)
    assert set(table.quiet_days) == {12}
    assert set(table.n) == {2}
    assert len(ledger) == 14 * len(replay.ARMS)
    with pytest.raises(ValueError, match="Overlapping"):
        replay.score([test, test], 3., 7, config)


def test_count_only_equals_direct_cell_prediction():
    rate = metrics.day("winter", "day", "delay", 4., [.03, .06])
    base = metrics.day("winter", "day", "base", 2., [.05, .07])
    direct = metrics.day("winter", "day", "count_only", 4., [.10, .14])
    joined = count_only.combine(pd.DataFrame([rate, base])).iloc[-1]
    for k in ("expected", "count", "spatial", "full"):
        assert joined[k] == pytest.approx(direct[k])
    with pytest.raises(ValueError, match="Mismatched"):
        count_only.combine(pd.DataFrame([rate, dict(base, n=3)]))
