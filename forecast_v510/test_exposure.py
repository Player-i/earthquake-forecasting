"""Synthetic checks for integration panels built without evaluation queries."""
import numpy as np
import pandas as pd
import pytest

from forecast_v510 import exposure


class ToyBase:
    dat = {"name": "SCEDC_20"}

    def __init__(self, events):
        self.t = np.asarray(events, dtype=float)
        self.calls = []

    def expected_region(self, edges):
        return 1. + np.searchsorted(self.t, edges[1:], side="left")

    def sample_controls(self, start, end, draws, rng):
        self.calls.append((start, end, draws))
        mass = self.expected_region(np.array([start, end]))[0]
        n = round(draws * mass)
        return dict(t=rng.uniform(start, end, n), la=np.full(n, 34.12351),
                    lo=np.full(n, -117.00149), n=n, Lam=mass, L=mass/n)


@pytest.fixture
def calls(monkeypatch):
    batches = []

    def features(base, t, la, lo, groups):
        batches.append((len(t), groups))
        # The history used in a feature stops at the query, even though the
        # sampling distribution is constructed at the end of the block.
        return pd.DataFrame(dict(prior=np.searchsorted(base.t, t), lat=la, lon=lo))

    monkeypatch.setattr(exposure.npp, "features", features)
    return batches


def test_seeds_block_masses_and_reporting_cells(calls):
    base = ToyBase([42., 76.])
    frame = exposure.sample(base, [30., 60., 90.])
    assert base.calls == [(30., 60., 2.), (60., 90., 2.)]
    assert calls == [(10, ("cat", "base", "loc"))]
    assert not frame.is_target.any() and (frame.ev == -1).all()
    np.testing.assert_array_equal(frame.block, [0]*4 + [1]*6)
    np.testing.assert_array_equal(frame.groupby("block").L.sum(), [2., 3.])
    np.testing.assert_array_equal(frame.t, np.r_[np.random.default_rng(5100).uniform(30, 60, 4),
                                                  np.random.default_rng(5101).uniform(60, 90, 6)])
    np.testing.assert_allclose(frame.la, 34.124)
    np.testing.assert_allclose(frame.lo, -117.001)
    np.testing.assert_array_equal(frame.la, frame.lat)
    np.testing.assert_array_equal(frame.lo, frame.lon)


def test_prefix_unchanged_by_future_or_tied_reports(calls):
    short = exposure.sample(ToyBase([1., 33.]), [0., 30., 60.])
    full = exposure.sample(ToyBase([1., 33., 60., 60., 70., 180.]), [0., 30., 60., 90.])
    pd.testing.assert_frame_equal(short, full[full.block < 2])
    assert len(calls) == 2


@pytest.mark.parametrize("edges", [[], [1], [0, 30, 32], [30, 0], [0, np.nan], [[0, 30]]])
def test_invalid_calendar(edges, calls):
    with pytest.raises(ValueError, match="30-day"):
        exposure.sample(ToyBase([]), edges)
    assert not calls


@pytest.mark.parametrize("field,bad", [
    ("t", [0., 30.]), ("t", [-1., 10.]), ("la", [0.]), ("lo", [1., np.inf]),
    ("n", 1), ("L", .49), ("Lam", 1.01),
])
def test_incomplete_or_out_of_block_draw(field, bad, calls):
    base = ToyBase([])
    draw = base.sample_controls(0, 30, 2., np.random.default_rng(123))
    draw[field] = bad
    base.sample_controls = lambda *args: draw
    with pytest.raises(ValueError, match="block 0"):
        exposure.sample(base, [0, 30])
    assert not calls


def test_no_silent_gap_at_tiny_exposure(calls):
    base = ToyBase([])
    base.expected_region = lambda edges: np.array([.1])
    base.sample_controls = lambda *args: dict(Lam=.1, n=0, L=.1)
    with pytest.raises(ValueError, match="Empty"):
        exposure.sample(base, [0, 30])
    assert not calls


def test_independent_seeds_reproducible(calls):
    base = ToyBase([1., 59.])
    primary = exposure.sample(base, [0, 30, 60])
    repeated = exposure.sample(base, [0, 30, 60], seed=np.int64(5100))
    second = exposure.sample(base, [0, 30, 60], seed=6100)
    pd.testing.assert_frame_equal(primary, repeated)
    assert not np.array_equal(primary.t, second.t)
    np.testing.assert_array_equal(second.t[second.block == 1],
                                  np.random.default_rng(6101).uniform(30, 60, 6))
    np.testing.assert_array_equal(primary.L, second.L)


@pytest.mark.parametrize("seed", [-1, 1.5, True, np.bool_(False)])
def test_invalid_seed(seed, calls):
    with pytest.raises(ValueError, match="seed"):
        exposure.sample(ToyBase([]), [0, 30], seed=seed)
    assert not calls
