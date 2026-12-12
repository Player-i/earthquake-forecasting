"""Synthetic controls for the inverse-multiplier update."""
import numpy as np
import pandas as pd
import pytest

from forecast_v58.feedback import adjust


DAYS = np.arange(-60, 101)


def frame(times, flags):
    return pd.DataFrame(dict(t=times, is_target=np.asarray(flags, dtype=bool)))


def test_warmup_midnight_ties_and_stale_comparison():
    f = frame([0., 0., 2., 29.9, 30., 30., 59.99, 60., 60., 60.9, 61.],
              [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    mult = {"v54": np.ones(len(f))}
    expected = np.where(DAYS < 30, .2, .1)
    recent = adjust(f, mult, DAYS, expected)
    stale = adjust(f, mult, DAYS, expected, lag=30)
    np.testing.assert_array_equal(recent[:7], 1.)
    np.testing.assert_array_equal(stale[:7], 1.)
    # Recent includes both day 30 reports. Stale includes both day 0
    # reports. Neither sees either day 60 report before day 61.
    np.testing.assert_allclose(recent[7:], [23/23, 23/23, 23/23, 23/23])
    np.testing.assert_allclose(stale[7:], [24/26, 24/26, 24/26, 24/25.9])
    for lag in (0, 30):
        np.testing.assert_allclose(adjust(f, mult, DAYS, expected, lag),
                                   adjust(f, mult, DAYS, expected, lag, raw=True))


def test_two_cells_equal_total_but_different_location_errors():
    f = frame([40.] * 10 + [60.], [1] * 10 + [0])
    expected = np.full(len(DAYS), 8/30)
    # Exposure 4 per cell and g=(0.5, 2) imply means (2, 8).
    for a in (2, 8):
        mult = {"v54": np.array([.5]*a + [2.]*(10-a) + [1.])}
        got = adjust(f, mult, DAYS, expected)[-1]
        raw = adjust(f, mult, DAYS, expected, raw=True)[-1]
        assert raw == pytest.approx(30/28)
        if a == 2:
            assert got == pytest.approx(1.)
        else:
            d = 32.5/17
            assert got == pytest.approx((17 + 20*d) / (8 + 20*d))


def test_extreme_weight_leaves_window_without_cancellation():
    f = frame([30., 40., 60., 61.], [1, 1, 0, 0])
    mult = {"v54": [1.e-300, .5, 1., 1.]}
    with np.errstate(over="raise", invalid="raise"):
        got = adjust(f, mult, DAYS, np.zeros(len(DAYS)))
    assert got[2] == pytest.approx(1.05)
    assert got[3] == pytest.approx(42/40)


@pytest.mark.parametrize("raw", [True, False])
def test_quiet_and_burst_clipping(raw):
    f = frame([60., 61.] + [80.]*30 + [100.], [0, 0] + [1]*30 + [0])
    mult = {"v54": np.ones(len(f))}
    expected = np.where(DAYS == 30, 30., 0.)
    result = adjust(f, mult, DAYS, expected, raw=raw)
    assert result[0] == .8
    assert result[1] == 1.
    assert result[-1] == 1.25
    assert adjust(f.iloc[:0], {"v54": []}, DAYS, expected, raw=raw).size == 0


@pytest.mark.parametrize("lag", [0, 30])
def test_prefix_control_and_query_invariance(lag):
    rng = np.random.default_rng(802)
    f = frame(rng.integers(0, 202, size=140)/2, rng.uniform(size=140) < .6)
    f["L"] = np.nan
    g = np.exp(rng.normal(size=len(f)))
    g[~f.is_target] = np.nan
    expected = rng.uniform(0., 2., len(DAYS))
    result = adjust(f, {"v54": g}, DAYS, expected, lag)
    for i in np.flatnonzero(f.t >= 60):
        end = np.floor(f.t[i]) - lag
        use = (f.is_target & (f.t < end)).to_numpy(copy=True)
        window = use & (f.t >= end - 30).to_numpy()
        weights = 1. / g[window]
        s = weights.sum()
        d = max(1., (weights**2).sum()/s) if s else 1.
        e = expected[(DAYS >= end - 30) & (DAYS < end)].sum()
        assert result[i] == pytest.approx(np.clip((s + 20*d)/(e + 20*d), .8, 1.25))
        # Leave only past targets and the query. Changing the query label,
        # query prediction or future exposure cannot change the update.
        use[i] = True
        small = f.loc[use].copy()
        small.loc[i, "is_target"] = False
        shorter = adjust(small, {"v54": np.where(small.is_target, g[use], 1.e8)},
                         DAYS, np.where(DAYS < end, expected, 1.e6), lag)
        assert result[i] == shorter[use[:i].sum()]


def test_invalid_inputs():
    f = frame([60.], [1])
    m, e = {"v54": [1.]}, np.ones(len(DAYS))
    for lag in (-1, .25, True, 31):
        with pytest.raises(ValueError, match="lag"):
            adjust(f, m, DAYS, e, lag)
    for values in ([], [0.], [np.inf], [np.nan]):
        with pytest.raises(ValueError, match="multipliers"):
            adjust(f, {"v54": values}, DAYS, e)
    for days in (DAYS[:60], DAYS+.25, DAYS[::2]):
        with pytest.raises(ValueError, match="days"):
            adjust(f, m, days, e)
    for bad in (e[:-1], -e, e*np.nan):
        with pytest.raises(ValueError, match="exposure"):
            adjust(f, m, DAYS, bad)
    for t in (-.1, 101., np.nan):
        with pytest.raises(ValueError):
            adjust(f.assign(t=t), m, DAYS, e)
    with pytest.raises(ValueError, match="Boolean"):
        adjust(f.assign(is_target=1), m, DAYS, e)
