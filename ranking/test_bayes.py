"""Synthetic histories only. Java fixture provenance is in BAYES.md."""
import numpy as np
import pandas as pd
import pytest

from ranking import bayes


def _history(counts):
    rows = [(i, 172_800_000 * j // n, 3., .2)
            for i, n in enumerate(counts) for j in range(1, n + 1)]
    return pd.DataFrame(rows, columns=["id", "ms", "mag", "r"])


def test_java_reference():
    # Same five synthetic seeds as the generic benchmark. The posterior
    # supports in Java have 263, 65, 51, 17 and 248 entries respectively.
    f = pd.DataFrame([
        (0, -31.1, -72.4, 5.1, 2.02),
        (1, -41.4, 174.8, 6.7, 2.00),
        (2, 39.5, 33.1, 7.7, 2.03),
        (3, -36., -71., 8.4, 2.00),
        (4, -35., 181., 5., 2.01),
    ], columns=["id", "lat", "lon", "mag", "start"], index=[5, 4, 1, 2, 4])
    h = _history([0, 27, 5, 412, 2])
    expected = [
        [0.024635602546834594, 0.002523939921862094, 0.0002530155217431618],
        [0.7768252485191117, 0.14237899597974174, 0.015278802303466616],
        [0.26965354204100167, 0.031137262946924076, 0.0031603742425184416],
        [0.9999999998094594, 0.8990529268593265, 0.20537652953517666],
        [0.08310832959047382, 0.008787932661481647, 0.0008838292486465924],
    ]
    probs = bayes.predict(f, h.iloc[::-1])
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-15)
    assert np.all(np.diff(probs, axis=1) < 0.)
    assert bayes.predict(f.iloc[:0], h.iloc[:0]).shape == (0, 3)


def test_count_sufficiency_and_forecast_clock():
    f = pd.DataFrame(dict(id=range(5), mag=5.8, lat=-35., lon=181.,
                          start=[2., 2., 2., 2., 2.04]))
    h = _history([0, 1, 1, 20, 1])
    h.loc[h.id == 1, ["ms", "mag", "r"]] = [1, 2.95, .95]
    quiet, early, late, active, delayed = bayes.predict(f, h)
    np.testing.assert_array_equal(early, late)
    assert np.all((quiet < early) & (early < active))
    assert np.all(delayed < late)
    np.testing.assert_allclose(bayes.predict(f.iloc[:1], _history([]))[0], quiet)


def test_guardrails():
    f = pd.DataFrame(dict(id=[0], mag=5.4, lat=-35., lon=181., start=2.02))
    h = _history([1])
    for ms in [0, 172_800_001, np.nan]:
        with pytest.raises(ValueError, match="48 hours"):
            bayes.predict(f, h.assign(ms=ms))
    with pytest.raises(ValueError, match="48 hours"):
        bayes.predict(f.assign(start=1.99), h)
    with pytest.raises(ValueError, match="California"):
        bayes.predict(f.assign(lat=35., lon=-120.), h)
