"""Check forecast boundaries, the independent 2026 restart and window winners."""
import math

import numpy as np
import pandas as pd
import pytest

from challenge_recent import report


def test_both_forecast_origins_exclude_scored_data():
    from challenge_recent.run import window
    t = np.array([1., 3., 5., 5., 7., 8.])
    data = {k: t for k in ("t", "time", "la", "lo", "m")}
    fit = window(data, 5., 5.)
    test = window(data, 5., 8.)
    assert fit["test_idx"].size == 0
    for k in data:
        np.testing.assert_array_equal(fit[k], t[:2])
        np.testing.assert_array_equal(test[k], t[:5])
    np.testing.assert_array_equal(test["test_idx"], [2, 3, 4])


def test_reset_removes_prior_counts_and_mass():
    events = np.array([0, 5, 9, 42])
    previous = np.array([0., 10., 30., 15.])
    reset = report.reset(events, previous, 2)
    np.testing.assert_allclose(reset, [1., 200/210, 1., 209/215])
    previous[2] = 1000.
    events[1] = 1000
    events[-1] = 200
    np.testing.assert_array_equal(reset, report.reset(events, previous, 2))
    with pytest.raises(ValueError):
        report.reset(events, previous, 4)


def test_forecast_winner_does_not_switch_within_window():
    scores = np.zeros(86)
    q = pd.DataFrame({"events": np.arange(1, 87), "v510": scores})
    for label in ("", "dense_"):
        for key in ("v510", "repeat", "recent_raw", "recent_online", "recent_reset",
                    "recent_online_repeat", "recent_reset_repeat"):
            q[label+key] = scores.copy()
    q.loc[0, "recent_raw"] = 1000.
    q.loc[1, "recent_online"] = 999.
    row = report.summarize(q).iloc[0]
    assert row.best_rival == "recent_raw"
    assert row.gain == pytest.approx(math.exp(-1000./sum(range(1, 75))))


def test_replay_and_first_update_after_refit():
    folder = report.ml.ROOT / "challenge_recent"
    report.write(folder, check=True)
    b = report.ml.read(folder / "blocks.csv")
    for prefix in ("", "dense_"):
        np.testing.assert_array_equal(b[prefix+"recent_online"][:74],
                                      b[prefix+"recent_reset"][:74])
        for i in (0, 74):
            assert b.loc[i, prefix+"recent_reset"] == b.loc[i, prefix+"recent_raw"]
