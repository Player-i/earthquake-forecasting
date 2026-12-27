"""Checks for the benchmark feature arm without downloading any catalogs."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_v54 import features


def base(seconds, marks):
    t = np.array(seconds, dtype=float) / 86400.
    return SimpleNamespace(t=t, la=np.full_like(t, 34.), lo=np.full_like(t, -117.),
                           m=np.array(marks, dtype=float), mc=2.)


def queries(seconds):
    return pd.DataFrame(dict(t=np.asarray(seconds) / 86400., la=34., lo=-117.),
                        index=np.arange(len(seconds)) * 2 + 3)


def test_strict_history_and_row_identity():
    frame = queries([100, 0, 1, 3, 0])
    frame["is_target"] = [True, False, True, True, False]
    history = base([0, 1, 1, 3, 99, 100, 101], [6, 3, 4, 3, 5, 7, 8])
    got = features.augment(history, frame)
    assert tuple(got.columns) == features.SPATIAL + features.VISIBILITY
    assert got.index.equals(frame.index)
    assert np.isfinite(got.values).all()
    for i, q in frame.iterrows():
        use = history.t < q.t
        truncated = base(history.t[use] * 86400, history.m[use])
        expected = features.augment(truncated, frame.loc[[i], ["t", "la", "lo"]])
        np.testing.assert_allclose(got.loc[i], expected.loc[i], rtol=1e-12)
    assert not got.loc[frame.t == 0].to_numpy().any()
    assert features.augment(history, frame.iloc[:0]).shape == (0, 12)


def test_spatial_kernel_at_single_source():
    result = features.augment(base([0], [2]), queries([60])).iloc[0]
    weights = np.array([.6, .3, .1])
    var = .01 + np.array([.25, 1.5, 5])**2
    expected = (120 / 86400.)**-1.1 / (2 * np.pi * var)
    assert result.blur_log_mass == pytest.approx(np.log1p(weights @ expected))
    assert result.blur_mid_contrast == pytest.approx(np.log1p(expected[1]) - np.log1p(expected[0]))
    assert result.blur_offset == 0
    assert result.blur_concentration == pytest.approx(1)
    assert result.blur_log_age == pytest.approx(np.log1p(60))
    assert not result[list(features.VISIBILITY)].any()


def test_tied_survivor_and_exception():
    # Both reports at 60 s see the same mainshock, never one another.
    history = base([0, 60, 60], [6.5, 4, 2])
    result = features.augment(history, queries([60, 120, 172800]))
    assert result.visibility_gap.iloc[0] == 1.5
    assert result.visibility_gap.iloc[-1] == 0.
    w = 1 / (1 + 60 / 3600)
    first = 1 / (1 + 120 / 3600)
    row = result.iloc[1]
    assert row.visibility_survivors == pytest.approx(np.log1p(w))
    assert row.visibility_exceptions == pytest.approx(np.log1p(w))
    missed = w * (10**1.5 - 1)
    assert row.visibility_count_deficit == pytest.approx(np.log1p(missed / (1 + first + 2*w)))
    prod = 1 + first * 10**3.6 + w * (10**1.6 + 1)
    deficit = 5*w * 10**1.5 * (1 - 10**-.3)
    assert row.visibility_productivity_deficit == pytest.approx(np.log1p(deficit / prod))
    assert row.visibility_past_gap == pytest.approx(3*w / (1 + first + 2*w))


def test_window_and_batch_invariance(monkeypatch):
    b = base(np.arange(97), [6.5] + [2]*96)
    frame = queries([98, 0, 3, 45, 123, 90])
    original = features.augment(b, frame)
    # Mainshock has left the 96-report window. Its effect on the history
    # of earlier reports can persist in the exception count.
    assert original.visibility_gap.iloc[0] == 0.
    assert original.visibility_exceptions.iloc[0] > 0.
    monkeypatch.setattr(features, "_BATCH", 2)
    pd.testing.assert_frame_equal(original, features.augment(b, frame))


def test_invalid_input():
    with pytest.raises(ValueError, match="sorted"):
        features.augment(base([1, 0], [2, 3]), queries([2]))
    with pytest.raises(ValueError, match="finite"):
        features.augment(base([0], [2]), queries([np.nan]))
