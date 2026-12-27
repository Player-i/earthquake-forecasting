import numpy as np
import pandas as pd
import pytest

from forecast_v530.joint import categories, compare, scores, summarize


def sample():
    return pd.DataFrame([
        dict(panel="test", vid=v, days=7, threshold=m, t0=1, lat=1., lon=1.,
             radius=10., component=v//2, y=int(v>=m-2),
             p=.6 if m==3 else .2, nested=.4 if m==3 else .1,
             gamma=.4 if m==3 else .3)
        for v in range(3) for m in (3, 4)
    ])


def test_renormalization_and_scores():
    p = categories(np.array([0., .8, 1.]), np.array([0., .2, 1.]))
    np.testing.assert_allclose(p.sum(axis=1), 1.)
    np.testing.assert_allclose(p[0], np.array([1., 1e-6, 1e-6])/(1+2e-6))
    l, b = scores(p, np.arange(3))
    np.testing.assert_allclose(np.exp(l), [1/(1+2e-6), .6, 1/(1+2e-6)])
    assert b[1] == pytest.approx(.24)


def test_one_joint_decision_per_issue_and_fixed_blend():
    s = summarize(sample().iloc[::-1])
    assert len(s) == 8
    assert s.sequences.eq(3).all() and s.groups.eq(2).all()
    j = s[s.target=="joint"]
    assert set(j.reference) == {"nested", "usgs"}
    expected = np.log([.5, .35, .15]).mean()
    assert np.allclose(j.mean_log, expected)
    old = s[s.reference=="old_blend"].set_index("target")
    assert old.loc["M3","gain"] == 1.
    assert old.loc["M4","gain"] != 1.


def test_invalid_pairs_fail_closed():
    for col, value, index in [("p", .7, 1), ("nested", .5, 1), ("y", 1, 1),
                              ("p", np.nan, 0), ("radius", 11., 1)]:
        d = sample()
        d.loc[index, col] = value
        with pytest.raises(ValueError):
            summarize(d)
    with pytest.raises(ValueError):
        summarize(sample().iloc[1:])


def test_single_group_resamples_together():
    row, = compare({"blend": np.array([.2, .8]), "usgs": np.array([.5, .5])},
                   np.array([0, 0]), np.array([7, 7]))
    assert row["low"] == row["gain"] == row["high"]
    assert row["gain"] == pytest.approx(.8)
