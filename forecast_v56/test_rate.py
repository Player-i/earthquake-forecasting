"""Synthetic tests of completed-day count updates and the stale comparison."""
import numpy as np
import pytest

from forecast_v56.rate import factor


def test_midnight_ties_warmup_and_stale_window():
    days = np.arange(-60, 2)
    expected = np.where(days < -30, 2., 1.)
    times = [-61., -60., -30.1, -30., -30., -.01, 0., 0., .1, 1.]
    queries = [1., 0., .7, np.nextafter(1., 0.), 0.]
    # At day 0 the recent window contains both -30 ties and -.01.
    # Day 1 drops both ties and includes both midnight reports and .1.
    np.testing.assert_allclose(factor(times, queries, days, expected),
                               [24/50, 23/50, 23/50, 23/50, 23/50])
    # The older window starts at -60 and excludes both -30 ties at day 0.
    np.testing.assert_allclose(factor(times, queries, days, expected, lag=30),
                               [23/79, 22/80, 22/80, 22/80, 22/80])


def test_quiet_days_and_unit_factor():
    days = np.arange(-31, -1)
    assert factor([], [-.25], days, np.ones(30))[0] == pytest.approx(20/50)
    assert factor([], [-.25], days, np.zeros(30))[0] == 1.
    assert factor(days, [-.25], days, np.ones(30))[0] == 1.
    assert factor([], [], days, np.ones(30)).shape == (0,)


@pytest.mark.parametrize("lag", [0, 30])
def test_prefix_and_query_invariance(lag):
    rng = np.random.default_rng(413)
    times = np.sort(rng.integers(-180, 90, 500) / 2)
    days = np.arange(-90, 46)
    expected = rng.uniform(0., 5., len(days))
    queries = np.array([7., 12.9, -20.1, 0., 40., 7., 7.6])
    result = factor(times, queries, days, expected, lag)
    for t, value in zip(queries, result):
        end = np.floor(t) - lag
        n = sum(end - 30 <= u < end for u in times)
        e = sum(x for d, x in zip(days, expected) if end - 30 <= d < end)
        assert value == pytest.approx((n + 20) / (e + 20))
        # Removing all other queries and every event or exposure from the
        # boundary onward must leave this prediction exactly unchanged.
        prefix = days < end
        short = factor(times[times < end], [t], days[prefix], expected[prefix], lag)
        assert value == short[0]


@pytest.mark.parametrize("lag", [-1, .5, True])
def test_bad_lag(lag):
    with pytest.raises(ValueError, match="lag"):
        factor([], [30], np.arange(30), np.ones(30), lag)


def test_bad_history():
    days = np.arange(60)
    expected = np.ones(60)
    for t in ([29.99], [61.]):
        with pytest.raises(ValueError, match="Incomplete"):
            factor([], t, days, expected)
    with pytest.raises(ValueError, match="Incomplete"):
        factor([], [59.9], days, expected, lag=30)
    with pytest.raises(ValueError, match="sorted"):
        factor([1., 0.], [60], days, expected)
    for bad in (days + .5, np.r_[days[:20], days[20:] + 1], []):
        with pytest.raises(ValueError, match="consecutive"):
            factor([], [60], bad, expected)
    for bad in (expected[:-1], -expected, expected * np.nan, expected[:, None]):
        with pytest.raises(ValueError):
            factor([], [60], days, bad)
    with pytest.raises(ValueError, match="finite"):
        factor([], [np.inf], days, expected)
