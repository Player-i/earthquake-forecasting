"""Synthetic release pairs only."""
import json

import numpy as np
import pandas as pd
import pytest

from forecast_v54 import delay


def catalog(*rows):
    return pd.DataFrame(rows, columns=["eid", "age", "mag"]).assign(
        lat=34., lon=-117., quality="A", nph=10)


def test_revisions_are_not_backfill_and_shrinkage_is_in_mass_units():
    early = catalog(("a", 1., 1.5), ("b", 1., 1.4))
    later = catalog(("a", 1., 4.), ("b", 1., 1.5), ("c", 1., 1.5))
    model = delay.fit([(early, later)])
    cells = json.loads(json.dumps(delay.describe(model), allow_nan=False))
    assert len(cells) == 36
    assert sum(r["later_only_mass"] for r in cells) == pytest.approx(
        1.02 ** -0.1 - 2.02 ** -0.1)
    np.testing.assert_allclose(delay.factor(model, early), [1 + 1/101, 1])


def test_empty_history_and_cells_without_exposure_get_no_extrapolation():
    empty = catalog()
    later = catalog(("x", 30., 2.5))
    model = delay.fit([(empty, later), (later, empty)])
    assert delay.factor(model, empty).shape == (0,)
    assert delay.factor(delay.fit([(empty, later)]), later).tolist() == [1.]
    assert delay.factor(delay.fit([(later, empty)]), later).tolist() == [1.]


def test_cap_and_activity_features_use_only_released_sources():
    early = catalog(("a", 1., 1.5))
    # The later-only shock and dense cluster must not label the early context.
    later = catalog(("s", 2., 4.), *[(str(i), 1., 1.5) for i in range(110)])
    model = delay.fit([(early, later)])
    probes = catalog(("below", 1., 1.4), ("edge", 1., 1.5), ("next", 1.01, 1.5),
                     ("bigger", 1., 2.5), ("shock", 1., 4.))
    assert delay.factor(model, probes).tolist() == [1., 2., 1., 1., 1.]
    busy = catalog(*[(str(i), 1., 1.5) for i in range(20)])
    assert np.all(delay.factor(model, busy) == 1)
    assert np.all(delay.factor(model, busy.iloc[1:]) == 2)


def test_shock_has_to_be_local_strictly_earlier_and_within_one_day():
    early = catalog(("s", 2., 4.), ("a", 1., 1.5))
    model = delay.fit([(early, catalog(("b", 1., 1.5)))])
    assert delay.factor(model, early)[1] > 1
    for age in (1., 2.01):
        assert delay.factor(model, early.assign(age=[age, 1.]))[1] == 1
    assert delay.factor(model, early.assign(lat=[34.2, 34.]))[1] == 1


@pytest.mark.parametrize("age", [0., -1., 30.1, np.nan])
def test_out_of_window_data_rejected(age):
    with pytest.raises(ValueError, match="ages"):
        delay.fit([(catalog(), catalog(("x", age, 1.5)))])
