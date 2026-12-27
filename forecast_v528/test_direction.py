"""Synthetic checks only. These tests need no catalog or model artifacts."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from forecast_v528.direction import RE, _axes, _nodes, _polar, _radius, correction


def _base(times=(3.,), lat=34., lon=-118.):
    n = len(times)
    return SimpleNamespace(t=np.array(times), la=np.full(n, lat), lo=np.full(n, lon),
                           lnA=np.zeros(n), D=np.ones(n), c=1.1, omega=.1, tau=7., rho=.5)


def _history(rows):
    return pd.DataFrame(rows, columns=['t', 'la', 'lo'])


def test_strict_time_and_signed_cell_mass():
    b = _base()
    h = _history([(1., 34., -117.99)])
    t = np.array([3., 4., 4.])
    lat, lon = np.array([34., 34., 34.01]), np.array([-117.99, -117.99, -118.])
    m = correction(b, t, lat, lon, h, 4)
    assert m[0] == 0 and m[1] > 0 and m[2] < 0
    np.testing.assert_allclose(m, correction(b, t, lat, lon, h, 8), rtol=1e-8)
    # Single eastern observation gives C^2+S^2=1/25. Use independent
    # haversine distances and the initial azimuth from true north.
    q, u, w = _nodes(lat[1:], lon[1:], 4)
    p, l = np.radians([34., -118.])
    r = 2*RE*np.arcsin(np.sqrt(np.sin((q-p)/2)**2 + np.cos(q)*np.cos(p)*np.sin((u-l)/2)**2))

    def az(a, x):
        return np.arctan2(np.sin(x-l)*np.cos(a),
                          np.cos(p)*np.sin(a)-np.sin(p)*np.cos(a)*np.cos(x-l))

    a0 = az(p, np.radians(-117.99))
    taper = (1-(r/20)**2)**2 * r**2/(r**2+.04)
    kernel = np.exp(-1/7)*2.1**(-1.1)*(1+r**2)**(-1.5)
    expected = (w*kernel*.75*taper*np.cos(2*(az(q, u)-a0))/5).sum(1)
    np.testing.assert_allclose(m[1:], expected, rtol=1e-10)


def test_no_future_or_coincident_information_even_in_dense_clusters():
    # For the earlier parent all nearest 32 entries are unusable. The
    # 16 nearest eligible points to the north should determine its axis.
    h = _history([(0., 34., -117.96)]*8 + [(1., 34.01, -118.)]*16 +
                 [(2., 34., -118.)]*40 + [(3., 34., -117.999)]*40 +
                 [(4., 34., -117.999)]*40)
    a = _axes(_base((3., 5.)), h)
    np.testing.assert_allclose(a[0], [-.8, 0.], atol=1e-13)
    np.testing.assert_allclose(a[:1], _axes(_base(), h[h.t < 3.]))
    assert a[1, 0] > .79
    assert np.all(_axes(_base(), _history([(1., 34., -119.), (3., 34., -117.99)])) == 0)


def test_contained_disk_and_clipped_cell():
    b = _base(lon=-121.99)
    h = _history([(1., 34., -121.98)])
    assert .9 < _radius(b.la, b.lo)[0] < 1.
    assert correction(b, [4.], [34.], [-121.975], h, 4)[0] == 0
    assert correction(_base(lat=32.), [4.], [32.001], [-118.],
                      _history([(1., 32.01, -118.)]), 4)[0] == 0
    _, _, weights = _nodes(np.array([32.]), np.array([-122.]), 4)
    expected = RE**2*np.radians(.0005)*(np.sin(np.radians(32.0005))-np.sin(np.radians(32.)))
    np.testing.assert_allclose(weights.sum(), expected, rtol=1e-9)


def test_spherical_ring_has_zero_mean():
    # Forward geodesic at constant radius from a source near a boundary.
    p, l = np.radians([36.91, -114.1])
    a = np.arange(96)*2*np.pi/96
    d = 9/RE
    q = np.arcsin(np.sin(p)*np.cos(d)+np.cos(p)*np.sin(d)*np.cos(a))
    u = l + np.arctan2(np.sin(a)*np.sin(d)*np.cos(p), np.cos(d)-np.sin(p)*np.sin(q))
    r2, c, s = _polar(p, l, q, u)
    np.testing.assert_allclose(r2, 81., rtol=1e-11)
    np.testing.assert_allclose([c.mean(), s.mean()], 0., atol=1e-12)
