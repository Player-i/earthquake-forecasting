"""Synthetic checks for chronology, scoring guards and stage boundaries."""
import numpy as np
import pandas as pd
import pytest

from m4 import model
from . import prior


def _panel():
    day = model.DAY
    times = np.array([day, 36 * day - 1, 36 * day, 75 * day, 121 * day])
    row = dict.fromkeys(model.KEYS, 0.)
    row.update(mag=5.5, mcat=3., n3=3, depth=10., radius=20., age=2., start=2.1,
               min_mag=2., cat_count=6, cat_maxmag=3.6, lat=35., reg_lat=35.,
               lon=-118., reg_lon=-118., climbed3=.58, climbed4=.16, etas3=.45, etas4=.1)
    x = pd.DataFrame([row] * len(times))
    x["id"] = list("abcde")
    x["split"] = ["dev", "dev", "dev", "test", "test"]
    x["cat_end"], x["t1"] = times, times + 7 * day
    y = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [1, 0]])
    u = np.tile([.60, .25], (len(x), 1))
    return x, y, u


def test_replay_maturity_boundary_and_order():
    x, y, u = _panel()
    out = prior.replay(x, y, u)
    cold = model.correct(x.iloc[:2], model.prior_path(x, y[:, 1]))[:, 1]
    np.testing.assert_array_equal(out.prior29[:2], cold)
    np.testing.assert_array_equal(out.prior25[:2], cold)
    changed = y.copy()
    changed[0] = [1, 1]
    other = prior.replay(x, changed, u)
    pd.testing.assert_frame_equal(out[:2], other[:2])
    # The first issue reaches 28 days of maturity exactly at issue c.
    assert out.prior29.iat[2] != other.prior29.iat[2]
    assert out.prior25.iat[2] != other.prior25.iat[2]

    # Unreleased labels and controls can be missing entirely.
    unknown = np.full((3, 2), np.nan)
    yy, uu = unknown.copy(), unknown.copy()
    yy[0], uu[0] = y[0], u[0]
    pd.testing.assert_frame_equal(out[:3], prior.replay(x[:3], yy, uu))
    idx = [3, 2, 4, 1, 0]
    shuffled = prior.replay(x.iloc[idx], y[idx], u[idx])
    pd.testing.assert_frame_equal(shuffled, out.iloc[idx].reset_index(drop=True))


def test_earlier_predictions_keep_both_vintages(monkeypatch):
    x, y, u = _panel()
    y[:] = [1, 1]
    u[:] = [.95, .9]
    corrected = model.correct(x, model.prior_path(x, y[:, 1]))
    starts = []

    def proposal(i, frame, p):
        if i == 1:
            np.testing.assert_allclose(p, corrected[frame.index], atol=1e-14, rtol=0)
        return np.tile([.9, .75], (len(p), 1)), "constant"

    original = prior.binary.run

    def capture(dataset, n, train):
        frame, _, labels, ref, start = dataset
        assert n == 25 and train[:-1].all() and not train[-1]
        assert np.isnan(labels[-1]) and np.isnan(ref[-1])
        starts.append((frame.index, start.copy()))
        return original(dataset, n, train)

    monkeypatch.setattr(prior.joint, "propose", proposal)
    monkeypatch.setattr(prior.binary, "run", capture)
    out = prior.replay(x, y, u)
    assert len(starts) == 3
    assert out.prior29.iat[0] != out.prior29.iat[2]
    for indices, start in starts:
        np.testing.assert_array_equal(start, out.prior29.iloc[indices])


def test_joint_grid_period_guard_and_stops(monkeypatch):
    x = pd.DataFrame({"split": ["dev", "test", "test"]})
    y = np.ones((2, 2), int)
    p = np.tile([.7, .2], (3, 1))
    tried = []

    def proposal(i, frame, start):
        tried.append(i)
        return np.array([[.9, .8], [.7, .1], [.9, .8]]), "mixed effects"

    monkeypatch.setattr(prior.joint, "propose", proposal)
    # Every step hurts the second period more than the allowed loss.
    assert prior._joint(x, p, y, p[:2]) == .2
    assert tried == list(range(1, 7))
    # In one period the best weight is .75. This also crosses the target.
    tried.clear()
    x["split"] = "dev"
    assert prior._joint(x, p, y, p[:2]) == pytest.approx(.65)
    assert tried == [1]
