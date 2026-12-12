from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import shapely

from forecast_v5.learner import npp
from .catalog import order_ties, restore
from .cells import mass, nodes
from .evaluate import ARMS, score
from .queries import area_km2, rows, snap


def test_inverse_requires_duplicate_mask_and_exact_seed():
    original = np.array([[-117., 33.], [-117., 34.], [-117., 33.]])
    perturbed = original.copy()
    perturbed[[0, 2]] += np.random.RandomState(42).uniform(-.0025, .0025, (2, 2))
    np.testing.assert_array_equal(restore(perturbed, 3, 2), original)
    with pytest.raises(ValueError):
        restore(perturbed[::-1], 3, 2)
    with pytest.raises(AssertionError):
        restore(np.vstack([perturbed, original[1]]), 3, 2)


def test_tie_order_independent_of_storage_order():
    data = dict(t=np.array([1., 1., 1.]), m=np.array([2.7, 2.6, 2.6]),
                la=np.array([34., 34., 33.]), lo=np.array([-117., -116., -115.]), time=np.ones(3))
    a = order_ties({k: v[::-1] for k, v in data.items()})
    b = order_ties(data)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(a["lo"], [-115., -116., -117.])


def test_identical_cell_for_control_and_report(monkeypatch):
    np.testing.assert_allclose(snap([-117.0005, 33.9995], .001), [-117., 34.])
    def sample(*args):
        return dict(n=1, Lam=1., t=[1.], la=[34.00049], lo=[-116.99951], L=1.)
    base = SimpleNamespace(dat={"name": "SCEDC_30"}, sample_controls=sample, t=np.array([1.]),
                           la=np.array([33.9995]), lo=np.array([-117.0005]))
    monkeypatch.setattr(npp, "features", lambda b, t, la, lo, groups: pd.DataFrame(dict(x=la, y=lo)))
    df = rows(base, 0., 2., 1., 0)
    assert df.is_target.tolist() == [True, False]
    for col in ("la", "lo", "x", "y"):
        assert df[col].nunique() == 1


def test_cells_partition_spherical_area_including_concavity_and_outside_centers():
    region = shapely.Polygon([(33.2, -117.1), (33.2, -115.8), (34.4, -116.4), (33.6, -116.6)])
    la, lo = np.indices((3, 3)).reshape(2, -1) + np.array([[33.], [-118.]])
    keep = shapely.area(shapely.intersection(region, shapely.box(la-.5, lo-.5, la+.5, lo+.5))) > 0
    la, lo = la[keep], lo[keep]
    idx, a, b, weight, clipped = nodes(region, la, lo, 1., 5)
    assert clipped and np.any(~shapely.intersects_xy(region, la, lo))
    assert shapely.intersects_xy(region, a, b).all()
    np.testing.assert_array_equal(np.unique(idx), np.arange(len(la)))
    assert weight.sum() == pytest.approx(area_km2(region.exterior.coords), rel=1e-11)


def test_integrated_rate_matches_analytic_latitude_strip():
    region = shapely.box(33., -118., 34., -116.)
    def mu(la, lo):
        return np.full(len(la), 2.)
    def rate(t, la, lo):
        return mu(la, lo) + t * (1 + (lo + 117.)**2), None
    base = SimpleNamespace(dat=dict(poly=region), mu_at=mu, rate=rate)
    values, clipped = mass(base, np.ones(2), np.array([33., 34.]), np.full(2, -117.), 1., 4, 6)
    area = npp.RE**2 * np.radians(1.) * (np.sin(np.radians(34.)) - np.sin(np.radians(33.)))
    assert clipped == 2
    assert values.sum() == pytest.approx(area * (3 + 1/12), rel=1e-11)


def test_identity_and_compensator():
    frame = pd.DataFrame(dict(t=[1., 30., 10., 31.], la=34., lo=-117., L=.5,
                              ev=[0, 1, -1, -1], is_target=[True, True, False, False]))
    data = dict(name="SCEDC_30", test_idx=np.arange(2),
                **{k: frame[k].to_numpy()[:2] for k in ("t", "la", "lo")})
    logs = dict(regional=np.log([2., 3.]), adaptive=np.log([1., 1.]))
    expected = dict(regional=np.array([.5, .5]), adaptive=np.array([.5, .5]))
    mult = {arm: np.ones(4) for arm in ARMS}
    mult["context"] *= 2.
    mult["v52"] *= 4./3.
    args = (data, frame, np.array([0., 30., 60.]), logs, expected, mult)
    table, errors = score(*args)
    np.testing.assert_array_equal(table.v3, table.regional)
    np.testing.assert_allclose(table.context - table.geometry, np.log(2.) - .5)
    np.testing.assert_allclose(table.v52 - table.regional, np.log(4./3.) - 1./6.)
    assert errors["v52", "geometry"] == 0.
    frame.loc[3, "lo"] += .0001
    with pytest.raises(ValueError, match="Off-grid"):
        score(*args)
