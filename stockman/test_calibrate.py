"""Analytical and synthetic checks of target-specific ETAS amplitudes."""
from types import SimpleNamespace

import numpy as np

from stockman import calibrate as cal
from stockman import panel


def test_auxiliary_map_normalized_at_boundary_and_dependent_only_on_past():
    history = SimpleNamespace(t=np.r_[np.arange(6), cal.START, cal.STOP],
                              la=np.full(8, 32.), lo=np.full(8, -122.))
    # The entire compact kernel lies inside the enumerated cells.
    y, x = np.meshgrid(32 + np.arange(60)*.001, -122 + np.arange(60)*.001)
    first = cal.auxiliary_map(history, y.ravel(), x.ravel())
    np.testing.assert_allclose(first.sum(), 1., rtol=1e-10)
    assert np.all(first >= 0)
    history.la[6:] = 35.
    np.testing.assert_array_equal(cal.auxiliary_map(history, y.ravel(), x.ravel()), first)


def test_amplitude_solution_and_inactive_component():
    # Each source component owns two disjoint events. The third has no reward.
    x = np.array([[.4, 0., 0.], [.2, 0., 0.], [0., .7, 0.], [0., .3, 0.]])
    exposure = np.array([3., 4., 2.])
    coef = cal.fit(x, exposure)
    np.testing.assert_allclose(coef, [2/3, .5, 0], atol=1e-7)
    np.testing.assert_allclose(coef @ exposure, len(x), atol=1e-7)


def test_source_partition_reproduces_reference_and_preserves_quiet_tail():
    times = np.r_[np.arange(6), cal.START + np.array([2, 2, 3, 34, 76, 77])]
    frame = dict(t=times, la=33 + .001*np.arange(len(times)),
                 lo=-118 + .002*np.arange(len(times)),
                 m=np.r_[2., 3., 2.5, 4.5, 3., 2., 3., 4., 2., 3., 2., 4.],
                 area=panel.AREA, mc=2., poly_xy=panel.RECT)
    params = dict(log10_mu=-6., log10_k0=-2., a=1.7, omega=.1, gamma=1., rho=.6,
                  log10_c=-2., log10_tau=3., log10_d=-.5)
    b = panel.npp.Base(frame, params=params, m_ref=1.95)
    edges = cal.START + np.arange(5)*30
    names, block, cell, ground, charge = cal.design(b, 3, edges)
    assert names == ["uniform", "auxiliary", "large", "small"]
    w = np.array([1., 0., 1., 1.])
    keep = (b.t >= cal.START) & (b.m >= 3)
    q = (b.t[keep], panel.snap(b.la[keep]), panel.snap(b.lo[keep]))
    np.testing.assert_allclose(cell @ w, panel.cells(b, *q), rtol=1e-10)
    np.testing.assert_allclose(ground @ w, b.rate(*q)[1], rtol=1e-10)
    np.testing.assert_allclose(charge @ w, b.expected_region(edges), rtol=1e-10)
    np.testing.assert_array_equal(block, [0, 0, 1, 2])
    assert np.all(charge[-1] > 0)


def test_calibrated_ledger_coverage():
    """Verify stored coefficients and matched event windows without ranking models."""
    import pandas as pd
    from stockman.summary import check_ledger

    coefs = pd.read_csv(panel.OUT / "calibrated_coefficients.csv")
    rows = pd.read_csv(panel.OUT / "calibrated_blocks.csv")
    check_ledger(rows)
    assert len(coefs) == len(panel.PAIRS)
    assert set(rows.model) == {"calibrated"}
    assert (rows.expected_1 == rows.expected_2).all()
    assert (coefs[["uniform", "auxiliary", "large", "small"]] >= 0).all().all()
    assert ((coefs.small == 0) == (coefs.cut == coefs.target)).all()
    expected = {"official": (2063, 195), "later": (1050, 100), "continuation": (169, 18)}
    for period, counts in expected.items():
        for target, count in zip((3, 4), counts, strict=True):
            subset = rows[(rows.target == target) & (rows.period == period)]
            assert set(subset.cut) == {c/10 for m, c in panel.PAIRS if m == target}
            _, first, end, _ = panel.WINDOWS[period]
            edges = np.r_[np.arange(cal.day(first), cal.day(end), 30.), cal.day(end)]
            by_cut = subset.pivot(index=["start", "end"], columns="cut", values="n")
            np.testing.assert_array_equal(by_cut.index.get_level_values(0), edges[:-1])
            np.testing.assert_array_equal(by_cut.index.get_level_values(1), edges[1:])
            assert (by_cut.sum() == count).all()
            assert (by_cut.nunique(axis=1) == 1).all()
