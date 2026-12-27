from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from .recovery import augment


def catalog(times, marks=None):
    t = np.asarray(times, dtype=float)
    return SimpleNamespace(t=t, mc=2., m=np.full(len(t), 2.) if marks is None else np.asarray(marks),
                           la=np.full(len(t), 34.), lo=np.full(len(t), -117.))


def frame(times):
    return pd.DataFrame(dict(t=np.array(times, dtype=float), la=34., lo=-117.))


def test_equal_time_and_future_rows_do_not_enter_features():
    c = catalog([0, 1, 1, 2], [3, 8, 7, 9])
    queries = frame([1, 0, 0.5, 1]).assign(ev=1, is_target=True, m=99).set_axis([8, 3, 8, 1])
    actual = augment(c, queries)
    expected = augment(catalog([0], [3]), queries[["t", "la", "lo"]])
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.shape == (4, 10)
    assert actual.index.equals(queries.index)


def test_one_trace_recovers_and_earlier_magnitude_changes_mask_only():
    query = frame([30 / 86400., 300 / 86400.])
    a = augment(catalog([0], [2]), query)
    b = augment(catalog([0], [4]), query)
    np.testing.assert_allclose(a.local_trace_30s, np.exp([-1., -10.]))
    np.testing.assert_allclose(b.local_trace_30s, a.local_trace_30s)
    np.testing.assert_allclose(b.local_mask_peak, np.exp([-.1, -1.]))
    np.testing.assert_allclose(a.local_mask_total, a.local_trace_30s)
    np.testing.assert_allclose(b.local_large_age_s, [30., 300.])
    assert (b.local_mark_balance > 0).all() and (a.local_mark_balance < 0).all()


def test_soft_spatial_weight_and_event_limit():
    base = catalog(np.zeros(65), [9.] + [2.] * 64)
    q = frame([30 / 86400.])
    q.la += np.degrees(20 / 6378.1)
    result = augment(base, q).iloc[0]
    assert result.regional_trace_30s == pytest.approx(64 / np.e)
    assert result.local_trace_30s == pytest.approx(32 / np.e)
    assert result.local_large_age_s == 86400.


def test_empty_inputs_and_invalid_times():
    q = frame([0.])
    pd.testing.assert_frame_equal(augment(catalog([]), q), augment(catalog([1]), q))
    assert augment(catalog([]), frame([])).shape == (0, 10)
    with pytest.raises(ValueError):
        augment(catalog([1, 0]), q)
    with pytest.raises(ValueError):
        augment(catalog([0]), frame([np.nan]))
