"""Synthetic checks against the pinned OpenSHA Java methods. See RJ.md."""
import numpy as np
import pandas as pd
import pytest

from adaptive import rj


def test_java_reference():
    # Generic model output before JSON rounding. The five Java grid support
    # sizes are 401, 382, 364, 367 and 401, covering both sides of M6.
    f = pd.DataFrame([
        (-31.1, -72.4, 5.1, 2.02),
        (-41.4, 174.8, 6.7, 2.00),
        (39.5, 33.1, 7.7, 2.03),
        (-36., -71., 8.4, 2.00),
        (-35., 181., 5., 2.01),
    ], columns=["lat", "lon", "mag", "start"], index=[15, 3, 7, 0, 3])
    expected = [
        [0.16759717187278814, 0.025735880939128698, 0.0027601318129436953],
        [0.8898919139496971, 0.4267503106483514, 0.08231715437205142],
        [0.9974689793178646, 0.8769660648170943, 0.37937206226568254],
        [0.9999934448510222, 0.9928032233648065, 0.795447485906335],
        [0.14332157505166773, 0.02079954070940089, 0.0022010005568446583],
    ]
    probs = rj.predict(f)
    np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-15)
    assert np.all(np.diff(probs, axis=1) < 0.)
    assert rj.predict(f.iloc[:0]).shape == (0, 3)


def test_generic_invariance_and_time_decay():
    f = pd.DataFrame(dict(lat=-35., lon=[181., -179., 181.], mag=5.8,
                          start=[2., 2., 2.03], depth=[10., 50., 10.], n3=[1, 80, 1]))
    early, equivalent, later = rj.predict(f)
    np.testing.assert_array_equal(early, equivalent)
    assert np.all(early > later)
    with pytest.raises(ValueError):
        rj.predict(f.assign(start=-1.))
