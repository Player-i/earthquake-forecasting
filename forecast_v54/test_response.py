"""Offline response checks with synthetic catalog releases."""
import json

import numpy as np
import pandas as pd
import pytest

from forecast_v54 import response


def releases(shifts):
    early = pd.DataFrame(dict(eid=[str(i) for i in range(len(shifts))], age=1.,
                              quality="A", nph=20, mag=2., lat=35., lon=-117.))
    later = early.assign(lat=35. + np.degrees(np.asarray(shifts)/6371))
    return early, later


def test_id_matching_tail_cap_and_unchanged_atom():
    early, later = releases([0., .5, -2., 40., 5.])
    # Exclude one vanished and one new report. Later metadata must not enter.
    later = later.iloc[::-1].assign(eid=["new", "3", "2", "1", "0"])
    model = response.fit([(early, later)])
    info = json.loads(json.dumps(response.describe(model), allow_nan=False))
    assert info["matched"] == 4 and info["clipped"] == 1
    assert info["estimates"][0]["counts"] == [1, 1, 2]
    weights, sigma = response.mixture(model, early)
    assert weights.shape == sigma.shape == (5, 3)
    np.testing.assert_allclose(weights, np.tile([.25, .25, .5], (5, 1)))
    np.testing.assert_allclose(sigma[0]**2, [0., .5**2/2, (2**2+15**2)/4])
    changed = later.assign(age=-1, quality="B", nph=-1, mag=-2)
    assert response.describe(response.fit([(early, changed)])) == info


def test_parent_pooling_and_unseen_groups():
    early, later = releases([0., .2, .6, 3.])
    early = early.assign(age=[1., 1., 2., 2.])
    model = response.fit([(early, later)])
    # With unseen quality, use age only. With unseen age, use global.
    source = early.iloc[[3, 0, 3]].assign(age=[2., 7., 1.], quality="X")
    weights, sigma = response.mixture(model, source)
    global_w = np.array([.25, .5, .25])
    np.testing.assert_allclose(weights[0], ([0, 1, 1] + 50*global_w)/52)
    np.testing.assert_allclose(weights[1], global_w)
    np.testing.assert_allclose(weights[2], ([1, 1, 0] + 50*global_w)/52)
    # The parent assigns 25 of its 50 pseudo-observations to component 1.
    mean_sq = (.2**2 + .6**2)/2
    assert 2*sigma[0, 1]**2 == pytest.approx((.6**2 + 25*mean_sq)/26)
    np.testing.assert_allclose(weights.sum(axis=1), 1.)


@pytest.mark.parametrize("field,values", [
    ("quality", ["A", "D"]), ("nph", [19, 20]), ("mag", [1.99, 2.]),
])
def test_early_features_separate_groups(field, values):
    early, later = releases([0., 2.])
    early[field] = values
    model = response.fit([(early, later)])
    weights, _ = response.mixture(model, early.iloc[::-1])
    assert 0 < weights[1, 2] < .5 < weights[0, 2] < 1


def test_repeat_ids_allowed_across_issues_only():
    early, later = releases([0., 0.])
    model = response.fit([(early, later), (early.assign(age=7.), later)])
    assert response.describe(model)["matched"] == 4
    weights, sigma = response.mixture(model, early)
    np.testing.assert_array_equal(weights, [[1, 0, 0], [1, 0, 0]])
    assert np.isfinite(sigma).all() and not sigma.any()
    assert response.mixture(model, early.iloc[:0])[0].shape == (0, 3)
    with pytest.raises(ValueError, match="duplicate"):
        response.fit([(early, later.iloc[[0, 0]])])
    with pytest.raises(ValueError, match="No matched"):
        response.fit([(early.iloc[:1], later.iloc[1:])])


def test_reject_invalid_reports():
    early, later = releases([0., 1.])
    for lon in [np.nan, 181.]:
        with pytest.raises(ValueError, match="coordinates"):
            response.fit([(early, later.assign(lon=lon))])
    for age in [0., 31.]:
        with pytest.raises(ValueError, match="age"):
            response.fit([(early.assign(age=age), later)])
