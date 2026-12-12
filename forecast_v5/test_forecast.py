"""Run without external catalogs."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from .geometry import augment, prior_neighbors
from .evaluation import score_blocks, summarize


def test_neighbors_match_exhaustive_search_on_each_prefix():
    rng = np.random.default_rng(22)
    points = rng.normal(size=(500, 3))
    queries = rng.normal(size=(105, 3))
    stop = rng.integers(0, 501, size=len(queries))
    stop[:5] = [500, 0, 255, 256, 257]
    got = prior_neighbors(points, queries, stop)
    for q, end, row in zip(queries, stop, got):
        truth = np.argsort(np.linalg.norm(points[:end] - q, axis=1))[:32]
        np.testing.assert_array_equal(row[:len(truth)], truth)
        assert (row[len(truth):] == -1).all()


def test_no_equal_or_future_time_features():
    # Include queries in different blocks in a nonchronological order.
    rng = np.random.default_rng(3)
    t = np.arange(530, dtype=float)
    t[261] = t[260]
    base = SimpleNamespace(t=t, la=rng.normal(35, .1, len(t)), lo=rng.normal(-117, .1, len(t)),
                           m=rng.uniform(2., 5., len(t)), mc=2.)
    q = pd.DataFrame(dict(t=[500., 260., 0., 1.], la=35., lo=-117.), index=[91, 0, 20, 33])
    features = augment(base, q)
    assert features.shape == (4, 30)
    assert features.at[20, "regional_count_1m"] == 0
    assert np.isnan(features.at[20, "distance_k1"])
    assert features.at[0, "regional_age"] == 1.
    assert np.isnan(features.at[33, "area_k8"])
    for field in ("la", "lo", "m"):
        getattr(base, field)[260:] += 1
    pd.testing.assert_frame_equal(features.iloc[1:], augment(base, q).iloc[1:])
    prefix = SimpleNamespace(t=t[:260], la=base.la[:260], lo=base.lo[:260], m=base.m[:260], mc=2.)
    pd.testing.assert_frame_equal(features.iloc[1:2], augment(prefix, q.iloc[1:2]))


def test_collinear_and_duplicate_locations_are_finite():
    base = SimpleNamespace(t=np.arange(50.), la=np.ones(50), lo=np.ones(50), mc=2., m=np.full(50, 2.))
    out = augment(base, pd.DataFrame(dict(t=[51.], la=[1.], lo=[1.])))
    assert out.at[0, "distance_k32"] == out.at[0, "offset_k32"] == 0.
    assert out.at[0, "area_k32"] > 0.
    assert not np.isinf(out.to_numpy()).any()


def example():
    data = dict(name="A", test_idx=np.arange(3), t=np.array([0., 30., 45.]),
                la=np.zeros(3), lo=np.zeros(3))
    base = SimpleNamespace(expected_region=lambda edges: np.array([1., 1.]))
    frame = pd.DataFrame(dict(is_target=[True]*3 + [False]*4, ev=[0, 1, 2, -1, -1, -1, -1],
                              t=[0., 30., 45., 1., 2., 3., 55.], la=0., lo=0., L=.5, log10_lam_base=0.))
    return data, base, frame, np.array([0., 30., 60.]), np.array([-1., -1.]), np.ones(7), np.full(7, 2.)


def test_score_penalizes_counts_and_weights_by_events():
    blocks, errors = score_blocks(*example())
    assert blocks.events.tolist() == [1, 2]
    np.testing.assert_array_equal(blocks.v3, blocks.regional)
    np.testing.assert_allclose(blocks.v5 - blocks.v3, [np.log(2) - 1.5, 2*np.log(2) - .5])
    row = summarize(blocks, errors).query("model == 'v5' and reference == 'v3'").iloc[0]
    assert row.gain == pytest.approx(2 * np.exp(-2 / 3))
    assert row.mc_se_nats == 0


def test_identity_control_cancels_exactly():
    args = list(example())
    args[-1] = args[-2].copy()
    table = summarize(*score_blocks(*args))
    for col in ("gain", "low_30d", "high_30d", "low_180d", "high_180d"):
        np.testing.assert_array_equal(table[col], 1.)


def test_event_mismatch_rejected():
    args = example()
    args[2].loc[1, "la"] += .1
    with pytest.raises(ValueError, match="locations"):
        score_blocks(*args)
