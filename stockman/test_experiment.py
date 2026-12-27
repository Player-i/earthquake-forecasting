"""Safety checks for held-out selection and the target-only likelihood."""
from types import SimpleNamespace

import numpy as np
import pytest

from stockman import climb, model, panel


def test_no_history_tie_reveals_self_or_later_events():
    t = np.array([1., 2., 3., 3., 4.])
    dat = dict(t=t, la=np.full(5, 34.), lo=np.full(5, -117.),
               m=np.array([2., 3., 4., 5., 6.]), mc=2., area=panel.AREA, poly_xy=panel.RECT)
    par = dict(log10_mu=-6., log10_k0=-2., a=1.5, omega=.1, gamma=1., rho=.6,
               log10_c=-2., log10_tau=3., log10_d=-.5)
    all_events = panel.RegionalBase(dat, params=par)
    prefix = {k: (v[:2] if k in ("m", "t", "la", "lo") else v) for k,v in dat.items()}
    past = panel.RegionalBase(prefix, params=par)
    xyz = np.array([[3., 34., -117.]])
    np.testing.assert_allclose(panel.features(all_events, xyz), panel.features(past, xyz),
                               equal_nan=True)
    np.testing.assert_allclose(panel.cells(all_events, *xyz.T), panel.cells(past, *xyz.T))
    np.testing.assert_allclose(all_events.expected_region([2., 3.]), past.expected_region([2., 3.]))
    np.testing.assert_allclose(panel.spatial(all_events, [2, 3], 13),
                               panel.spatial(all_events, [2, 2], 13))
    assert all(not len(v) for v in past.uniform_in_region(0, np.random.default_rng(42)))


def test_target_thinning_and_full_window_charges(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "CACHE", tmp_path)
    # 2 events but only one M4. Second interval deliberately has no target.
    xyz = np.array([[2., 34., -117.], [3., 35., -116.], [5., 33., -115.],
                    [42., 34., -115.], [10., 35., -119.], [34., 33., -118.]])
    np.savez(panel.path("official", 20), q=xyz, ids=[2, 7], m=[3.2, 4.1],
             probs=[.25, .05], mass=[10., 6.], cell=[.3, .4], ground=[5., 4.],
             edges=[0., 30., 60.], sizes=[2, 2], X=np.arange(6).reshape(6, 1), cols=["test"])
    p = model.Panel("official", 4, 20, extended=False)
    assert p.n == 1 and list(p.counts) == [1, 0]
    np.testing.assert_allclose(p.mass, [.5, .3])
    np.testing.assert_allclose(p.cell, [.02])
    np.testing.assert_allclose(p.ground, [.2])
    assert p.x.test.tolist() == [1, 2, 3, 4, 5]
    g = np.full(5, 2.)
    table = p.ledger("climbed", g, np.full(panel.KSPACE, 2.))
    np.testing.assert_allclose(table.reward, [np.log(.04), 0.])
    np.testing.assert_allclose(table.temporal_reward, [np.log(.4), 0.])
    np.testing.assert_allclose(table.expected, [1., .6])
    np.testing.assert_allclose(p.gain(g), np.log(2)-.8)
    with pytest.raises(ValueError, match="training periods"):
        model.Tree().fit(p)


def test_recipe_cannot_access_target_marks():
    columns = ["lat", "lon", "is_target", "L", "ev", "geom_distance_1", "recent_age",
               "log10_lam_base", "t", "la", "lo"]
    assert model.Tree().columns(columns) == ["lat", "lon", "log10_lam_base"]
    assert model.Tree("noloc").columns(columns) == ["geom_distance_1", "recent_age", "log10_lam_base"]
    assert len(climb.MOVES) == 30


def test_greedy_update_optimizes_paired_charge():
    # log(1+w) - (2/3)w is maximized at w=.5.
    p = SimpleNamespace(n=1, weights=np.array([0., 2/3]))
    old = [np.ones(2)]
    assert climb.blend_weight([p], old, [np.full(2, 2.)]) == pytest.approx(.5)
    assert climb.blend_weight([p], old, [np.array([.9, 2.])]) == 0.
    assert climb.blend_weight([p], old, [np.array([1.5, .5])]) == 1.
    with pytest.raises(ValueError):
        climb.blend_weight([p], old, [np.array([1., np.nan])])


def test_task_population_and_source_identity():
    # The only inputs below target are history. Compare exact times and cells
    # across cutoff arms, not just counts in the blocks.
    if not panel.path("official", 20).is_file():
        pytest.skip("Build cached panels first")
    for period in ["train", "val", "refit", "official"]:
        for target in (3, 4):
            xyz = None
            for t, cut in panel.PAIRS:
                if target != t:
                    continue
                p = model.Panel(period, t, cut, extended=False)
                if xyz is None:
                    xyz = p.xyz[:p.n]
                np.testing.assert_array_equal(p.xyz[:p.n], xyz)
                if period in ("train", "refit"):
                    assert p.x.is_target.sum() == p.n
                else:
                    np.testing.assert_allclose(np.bincount(p.block, weights=p.weights), p.mass)
