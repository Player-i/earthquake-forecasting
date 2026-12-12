from types import SimpleNamespace

import numpy as np
import pandas as pd

from .context import augment, contrast, local_variation, persistence


def test_interval_and_persistence_patterns():
    # The same mean interval can conceal alternating gaps.
    gaps = np.array([[2.]*7, [1., 3., 1., 3., 1., 3., 2.]])
    ages = np.cumsum(np.column_stack((np.ones(2), gaps)), axis=1)
    result = local_variation(ages)
    assert result[0] == 0 and result[1] > 0
    np.testing.assert_allclose(result, local_variation(ages * 5 + 11))
    assert np.isnan(local_variation(np.ones((1, 8)))[0])
    weights = persistence(np.array([[0., 0., 0.], [0., 1000., 0.]]), np.zeros((2, 3)))
    assert weights[0] > weights[1]


def test_recent_events_are_removed_from_reference_year():
    df = pd.DataFrame(dict(t=[365., 364.], log1p_n_r1_1d=np.log1p(5), log1p_n_r5_1d=np.log1p(5),
                           lrate_r1_365d=np.log(5.5), lrate_r5_365d=np.log(14.5)))
    val = contrast(df, 1, 5, 1)
    np.testing.assert_allclose(val[0], (5 - 5*.05) / np.sqrt(1 + 5*.05*.95))
    assert np.isnan(val[1])


def test_context_is_invariant_to_catalog_extension():
    def catalog(n):
        return SimpleNamespace(t=np.arange(320., 320. + n), la=np.arange(n)*.001 + 34.,
                               lo=np.full(n, -117.), mc=2., m=np.full(n, 2.))
    q = pd.DataFrame(dict(t=[370.], la=[34.05], lo=[-117.]), index=[73])
    for r in (1, 5, 25):
        for d in (1, 7):
            q[f"log1p_n_r{r}_{d}d"] = np.log1p(d)
        q[f"lrate_r{r}_365d"] = np.log(50.5)
    past = augment(catalog(50), q)
    assert past.shape == (1, 9) and np.isfinite(past).all().all()
    pd.testing.assert_frame_equal(past, augment(catalog(120), q))
    assert augment(catalog(0), q)["variation_8"].isna().all()
