from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from seven import geo
from stockman import panel, calibrate


def test_rectangular_reference():
    rng = np.random.default_rng(123)
    y = np.r_[32, 37, 37, 33., 33.002]
    x = np.r_[-122, -114, -122, -115., -115.002]
    b = SimpleNamespace(poly_xy=panel.RECT, t=calibrate.START + np.arange(-60, 4),
                        la=rng.uniform(32, 37, 64), lo=rng.uniform(-122, -114, 64),
                        rate=lambda t, lat, lon: (t + np.sin(lat*150)*np.cos(lon*150),))
    t = np.arange(2., 7.)
    assert_allclose(geo.area(panel.RECT), panel.AREA, rtol=1e-14)
    assert_allclose(geo.cells(b, t, y, x), panel.cells(b, t, y, x), rtol=1e-13)
    assert_allclose(geo.fraction(panel.RECT, y, x), calibrate.cell_fraction(y, x), rtol=1e-10)
    assert_allclose(geo.auxiliary(b, calibrate.START, y, x), calibrate.auxiliary_map(b, y, x),
                    rtol=1e-13)


def test_concave_tiling_and_auxiliary():
    # Inclined edges, a concave vertex, and cells whose centers lie outside.
    p = np.array([[33., -116.], [33.004, -115.999], [33.001, -115.998],
                  [33.004, -115.996], [33., -115.995], [33., -116.]])
    y, x = np.mgrid[33000:33005, -116000:-115994].reshape(2, -1) / 1000.
    b = SimpleNamespace(poly_xy=p, la=p[:, 0], lo=p[:, 1], t=np.arange(6),
                        rate=lambda t, lat, lon: (np.ones_like(t),))
    f = geo.fraction(p, y, x)
    assert_allclose(f.sum(), 1., atol=1e-9, rtol=0)
    assert_allclose(geo.cells(b, 2., y, x), f*geo.area(p[::-1]), rtol=1e-10)
    assert_allclose(geo.auxiliary(b, 5, y, x), f)
    mass = geo.auxiliary(b, 6, y, x)
    assert_allclose(mass.sum(), 1., atol=1e-9, rtol=0)
    assert np.all(mass[f == 0] == 0)
    assert np.all(mass[f > 0] > 0)


def test_diagonal_half_plane():
    # For a centered isotropic Gaussian the diagonal splits a square exactly.
    p = np.array([[0., 0.], [1., 0.], [1., 1.]])
    y, x = np.zeros(6), np.zeros(6)
    b = SimpleNamespace(poly_xy=p, la=y, lo=x, t=np.arange(6))
    mass = geo.auxiliary(b, 6, [0.], [0.])
    edge = geo.ndtr(.0005*geo.KM_DEG/.5) - .5
    assert_allclose(mass, [4*edge**2], rtol=1e-11)


def test_disconnected_intersection():
    # A U with two legs crossing the same cell and a bridge beyond its edge.
    p = np.array([[-2, -2], [4, -2], [4, 2], [-2, 2],
                  [-2, 1], [3, 1], [3, -1], [-2, -1]])*.00025
    b = SimpleNamespace(poly_xy=p, rate=lambda t, y, x: (np.ones_like(t),))
    result = geo.cells(b, [1, 2], [0., -.001], [0., 0.])
    assert_allclose(result, [geo.RE**2 * np.radians(.0005) * 2*np.sin(np.radians(.0005)), 0.], rtol=1e-12)
