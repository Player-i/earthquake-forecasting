"""Independent quadrature and grid checks on synthetic coordinates."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from .kernel import background, inside, mass


def points(*rows):
    return pd.DataFrame(rows, columns=["lat", "lon"])


def test_mask_half_open_and_unknown():
    frame = points((32., -122.), (36.999, -114.001), (37., -116.), (34., -114.),
                   (np.nan, -115.), (35., np.nan), (30., -118.))
    assert inside(frame).tolist() == [True, True, False, False, False, False, False]


def test_normalized_corner_mass_by_quadrature():
    corners = points((32., -122.), (36.999, -114.001))
    actual = mass(corners, corners, np.array([4., 25.]))
    for j, width in enumerate([4., 25.]):
        # Integrate from the outer edge of a corner cell toward the far edge.
        expected = 1.
        for span, longitude_factor in [(5., 1.), (8., np.cos(np.radians(34.5)))]:
            scale = 6371 * np.pi / 180 * longitude_factor / width
            def density(x):
                return np.exp(-.5 * (x * scale)**2)
            expected *= quad(density, -.0005, .0005)[0] / quad(density, -.0005, span-.0005)[0]
        assert actual[j, j] == pytest.approx(expected, rel=1e-10, abs=0.)


def test_mass_sums_to_one_and_retains_tails():
    src = points((32.004, -121.998), (34.5, -118.))
    widths = np.array([1., 5.])
    # Recover the sum across 40 million cells by separability.
    for j in range(len(src)):
        event, width = src.iloc[[j]], widths[j:j+1]
        lat = pd.DataFrame(dict(lat=32 + np.arange(5000)/1000, lon=src.lon[j]))
        lon = pd.DataFrame(dict(lat=src.lat[j], lon=-122 + np.arange(8000)/1000))
        total = mass(event, lat, width).sum() * mass(event, lon, width).sum()
        assert total / mass(event, event, width)[0, 0] == pytest.approx(1., abs=2e-12)
    tails = points((35., -118.), (34., -118.), (35., -118.))
    p = mass(src, tails, widths)
    assert p.shape == (3, 2)
    assert p[0, 1] == p[1, 1] == p[2, 1] > 0.


def test_background_eligibility_weights_and_uniform_floor():
    src = points((32., -122.), (32.1, -122.), (32., -122.), (37., -115.), (35., -115.))
    src["mag"] = [2., 4., 1.99, 3., np.nan]
    dst = points((32., -122.), (32., -122.), (36.999, -114.001))
    expected = .05 / 40_000_000
    for width, weight in [(4., .7), (25., .3)]:
        expected += .95 * weight * mass(src.iloc[:2], dst, [width, width]).mean(axis=1)
    actual = background(src, dst)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
    assert actual[2] == .05 / 40_000_000
    assert background(src, points()).shape == (0,)
    with pytest.raises(ValueError, match="No eligible"):
        background(src.iloc[2:], dst)


def test_empty_shapes_and_unknown_coordinates():
    valid = points((33., -115.))
    assert mass(points(), valid, []).shape == (1, 0)
    assert mass(valid, points(), [2.]).shape == (0, 1)
    assert mass(points(), points(), []).shape == (0, 0)
    with pytest.raises(ValueError, match="coordinates"):
        mass(valid, points((np.nan, -115.)), [2.])
    with pytest.raises(ValueError, match="cell center"):
        mass(valid, points((36.9999, -115.)), [2.])
    for bad in [[], [0.], [-1.], [np.nan], [np.inf], [1., 2.]]:
        with pytest.raises(ValueError, match="width"):
            mass(valid, valid, bad)
