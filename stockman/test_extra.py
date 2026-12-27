"""Synthetic checks for the optional past-only geometry and timing columns."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from stockman.extra import extra, _xyz, _prior, K


def history(times, la=None, lo=None, m=None):
    n = len(times)
    return SimpleNamespace(t=np.asarray(times, float),
                           la=np.full(n, 34.) if la is None else la,
                           lo=np.full(n, -117.) if lo is None else lo,
                           m=np.full(n, 2.5) if m is None else m,
                           mc=2.)


def test_nearest_at_block_boundaries():
    rng = np.random.default_rng(91)
    stop = np.array([4500, 4096, 4095, 4097, 4224, 0, 15, 128, 129, 255, 130])
    def points(n):
        return _xyz(rng.uniform(32, 37, n), rng.uniform(-122, -114, n))
    h, q = points(stop.max()), points(len(stop))
    actual = _prior(h, q, stop)
    dist = cdist(q, h)
    for i, count in enumerate(stop):
        expected = np.argsort(dist[i, :count])[:K]
        np.testing.assert_array_equal(actual[i, :len(expected)], expected)
        assert (actual[i, len(expected):] == -1).all()


def test_simultaneous_and_future_events_cannot_change_features():
    # Ties in both time and position, suffix extending across tree boundaries.
    n = 4280
    ts = np.repeat(np.arange(n//2), 2) / 1440.
    h = history(ts, m=np.arange(n) % 25 / 10 + 2)
    qt = ts[[0, 1, 24, 258, 4096, 4129, 4231, 4278]]
    actual = extra(h, qt, np.full(len(qt), 34.), np.full(len(qt), -117.))
    for i, t in enumerate(qt):
        mask = ts < t
        before = history(ts[mask], m=h.m[mask])
        expected = extra(before, [t], [34.], [-117.])
        pd.testing.assert_frame_equal(actual.iloc[[i]].reset_index(drop=True), expected, check_exact=True)


def test_sparse_and_empty_history():
    f = extra(history([0., .9998, 1., 1.], m=np.array([2., 4., 6., 7.])),
              [1., 0.], [34., 34.], [-117., -117.])
    assert f.shape == (2, 20)
    assert not np.isinf(f.to_numpy()).any()
    assert f.recent_count_1m.tolist() == [1, 0]
    assert f.recent_max_m_1h_25km.iloc[0] == 2.
    assert f.recent_distance.iloc[0] == 0.
    assert np.isnan(f.recent_distance.iloc[1])
    assert f.geom_distance_8.isna().all()
    assert extra(history([]), [], [], []).shape == (0, 20)
    with pytest.raises(ValueError, match="time-sorted"):
        extra(history([.5, .2]), [1.], [34.], [-117.])
