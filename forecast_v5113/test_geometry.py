"""Synthetic-only independent numerical and causality tests; no model scoring."""
import math
import unittest

import numpy as np
from scipy.integrate import dblquad, quad

from forecast_v5113.geometry import (
    ARM_NAMES, Cell, Source, causal_shape, density, issue_counts,
    masses_on_mask, rectangle_mass, temporal_mass, validate_cells,
)


def history():
    parent = Source(0.0, 0.0, 0.0, 0.25, 8.0, 2.0, "parent")
    # Invented horizontal directional history with no prior productivity.
    predecessors = [
        Source(float(x), 0.0, -float(i) - 1.0, -float(i) - 0.5, 0.0, 2.0, f"prior-{i}")
        for i, x in enumerate((-6, -4, -3, -2, -1, 1, 2, 3, 4, 6))
    ]
    return parent, predecessors


class GeometryTests(unittest.TestCase):
    def test_normalized_density(self):
        # Closed form independent radial integration in unit determinant coordinates.
        q, scale2 = 1.7, 2.0
        shape = np.diag((2.0, 0.5))
        integral, err = quad(lambda r: 2 * math.pi * r *
                             density(r * math.sqrt(2.0), 0, shape, scale2, q),
                             0, math.inf, epsabs=1e-10)
        self.assertAlmostEqual(integral, 1.0, places=9)
        self.assertLess(err, 1e-8)

    def test_rectangle_against_unrelated_nested_density_quadrature(self):
        parent = Source(0.3, -0.7, -1, 0, 1, 1.6, "parent")
        theta = 0.4
        R = np.array(((math.cos(theta), -math.sin(theta)),
                      (math.sin(theta), math.cos(theta))))
        shape = R @ np.diag((2.0, 0.5)) @ R.T
        q = 1.55
        for cell in (Cell(-1.2, 2.8, -0.3, 1.4),
                     Cell(4, 7, -8, -6), Cell(-8, -5, 2, 3)):
            direct, _ = dblquad(
                lambda y, x: density(x - parent.x, y - parent.y, shape,
                                     parent.scale2, q),
                cell.x0, cell.x1, lambda _: cell.y0, lambda _: cell.y1,
                epsabs=1e-10, epsrel=1e-9)
            conditional = rectangle_mass(cell, parent, shape, q)
            self.assertAlmostEqual(direct, conditional, places=9)

    def test_rectangle_tiling_no_center_density_approximation(self):
        parent, _ = history()
        q = 1.75
        shape = np.array(((1.7, .3), (.3, (1 + .3**2) / 1.7)))
        full = rectangle_mass(Cell(-5, 5, -2, 2), parent, shape, q)
        tiles = [Cell(x, x + 2.5, y, y + 2) for x in (-5, -2.5, 0, 2.5)
                 for y in (-2, 0)]
        subtotal = math.fsum(rectangle_mass(c, parent, shape, q) for c in tiles)
        self.assertAlmostEqual(full, subtotal, places=8)

    def test_shape_control_and_causal_parent_orientation(self):
        parent, prev = history()
        aligned = causal_shape(parent, prev)
        self.assertGreater(aligned[0, 0], aligned[1, 1])
        self.assertAlmostEqual(np.linalg.det(aligned), 1.0, places=13)
        self.assertLessEqual(aligned[0, 0], 2.5)
        # Earlier origin but report exactly at parent's availability.
        tied_report = Source(0, 20, -1, 0.25, 0, 1, "tied")
        delayed_report = Source(0, 20, -2, 1, 0, 1, "delayed")
        # Later origin strictly before current issue but not before parent origin.
        later_origin = Source(0, 10, 0.1, 0.2, 0, 1, "later-origin")
        self.assertTrue(np.array_equal(aligned, causal_shape(
            parent, prev + [tied_report, delayed_report, later_origin])))
        self.assertTrue(np.array_equal(causal_shape(parent, []), np.eye(2)))

    def test_equal_count_and_rotated_control_on_complete_disklike_rectangle(self):
        parent, prev = history()
        cells = [Cell(2, 4, -1, 1), Cell(-1, 1, 2, 4)]
        m = masses_on_mask(parent, cells, prev, 1.8)
        self.assertAlmostEqual(m["isotropic"][0], m["isotropic"][1], places=10)
        self.assertGreater(m["aligned"][0], m["aligned"][1])
        self.assertLess(m["rotated"][0], m["rotated"][1])
        np.testing.assert_allclose(m["aligned"], m["rotated"][::-1], rtol=1e-8)
        for arm in ARM_NAMES:
            self.assertAlmostEqual(m[arm].sum(), m["isotropic"].sum(), places=12)

    def test_mask_edge_matching_not_false_global_normalization(self):
        parent, prev = history()
        cells = [Cell(0, 4, 0, 1), Cell(0, 3, 1, 4), Cell(-2, 0, -1, 1)]
        m = masses_on_mask(parent, cells, prev, 1.5)
        self.assertGreater(m["isotropic"].sum(), 0)
        self.assertLess(m["isotropic"].sum(), 1)
        for arm in ARM_NAMES:
            self.assertAlmostEqual(m[arm].sum(), m["isotropic"].sum(), places=11)
        self.assertGreater(np.max(np.abs(m["aligned"] - m["isotropic"])), 1e-4)

    def test_temporal_integral_reference_and_additivity(self):
        origin, issue, end, c, p = -3., 0.2, 1.8, 0.03, 1.2
        t = temporal_mass(origin, issue, end, c, p)
        direct, _ = quad(lambda s: (p - 1) * c**(p-1) / (s-origin+c)**p,
                         issue, end)
        self.assertAlmostEqual(t, direct, places=12)
        split = 0.5
        pieces = temporal_mass(origin, issue, split, c, p) + temporal_mass(
            origin, split, end, c, p)
        self.assertAlmostEqual(t, pieces, places=12)
        self.assertAlmostEqual(temporal_mass(0, 0, 0.1, c, p),
                               1-(1+0.1/c)**(1-p), places=12)

    def test_fixed_issue_future_invariance_and_original_age(self):
        parent, prev = history()
        cells = [Cell(-2, 2, -2, 2), Cell(2, 4, -2, 2)]
        args = dict(background_density=0.002, c=0.03, p=1.2, q=1.75)
        issue, end = 1.0, 2.0
        rows = prev + [parent]
        observed = issue_counts(rows, cells, issue, end, **args)
        # Event originated before issue but has not arrived, and future/tied arrivals.
        later = [Source(1, 1, .3, 1.0, 500, 1, "tied"),
                 Source(0, 4, -1., 1.25, 1000, 1, "delayed"),
                 Source(1, 0, 1.1, 1.1, 500, 1, "future")]
        new = issue_counts(rows + later, cells, issue, end, **args)
        bg = np.array([c.area for c in cells]) * args["background_density"]
        m = masses_on_mask(parent, cells, prev, args["q"])
        t = temporal_mass(parent.origin, issue, end, args["c"], args["p"])
        for arm in ARM_NAMES:
            np.testing.assert_array_equal(new[arm], observed[arm])
            np.testing.assert_allclose(observed[arm], bg + parent.productivity*t*m[arm],
                                       rtol=1e-11)
            self.assertTrue(np.all(observed[arm] > 0))

    def test_background_only_and_no_orientation(self):
        cell = Cell(0, 2, 0, 3)
        args = dict(background_density=0.1, c=0.05, p=1.3, q=1.6)
        result = issue_counts([], [cell], 0, 2, **args)
        for arm in ARM_NAMES:
            np.testing.assert_allclose(result[arm], [1.2])
        row = Source(-1, 1, -1, 0.25, 1, 1, "prior")
        result = issue_counts([row], [cell], 1, 2, **args)
        np.testing.assert_array_equal(result["aligned"], result["isotropic"])

    def test_invalid_cells_and_parameters_fail_closed(self):
        with self.assertRaises(ValueError):
            validate_cells([Cell(0, 2, 0, 2), Cell(1, 3, 1, 3)])
        self.assertEqual(len(validate_cells([Cell(0, 2, 0, 2), Cell(2, 3, 0, 2)])), 2)
        with self.assertRaises(ValueError):
            validate_cells([Cell(0, 0, 0, 2)])
        parent, _ = history()
        with self.assertRaises(ValueError):
            rectangle_mass(Cell(0, 1, 0, 1), parent, 2*np.eye(2), 1.8)
        with self.assertRaises(ValueError):
            temporal_mass(0, 0, 1, .1, 1)
        with self.assertRaises(ValueError):
            issue_counts([], [Cell(0, 1, 0, 1)], 0, 1,
                         background_density=0, q=1.8, c=.1, p=1.1)

    def test_canonical_duplicate_sources_fail_closed(self):
        parent, prev = history()
        with self.assertRaisesRegex(ValueError, "duplicate eligible canonical event ID"):
            causal_shape(parent, prev + [prev[0]])
        # A nonidentical revision still has the same source identity.
        revised = Source(parent.x + 1, parent.y, parent.origin,
                         0.5, parent.productivity, parent.scale2, parent.event_id)
        args = dict(background_density=0.002, c=0.03, p=1.2, q=1.75)
        cell = Cell(-2, 2, -2, 2)
        for extra in (parent, revised):
            with self.assertRaisesRegex(ValueError, "duplicate eligible canonical event ID"):
                issue_counts([parent, extra], [cell], 1., 2., **args)
        malformed_id = Source(1, 1, 0, 0, 1, 2, " ")
        with self.assertRaisesRegex(ValueError, "lacks canonical event ID"):
            issue_counts([malformed_id], [cell], 1., 2., **args)

    def test_unavailable_ids_not_inspected_and_invalid_availability_rejected(self):
        parent, prev = history()
        args = dict(background_density=0.002, c=0.03, p=1.2, q=1.75)
        cell = Cell(-2, 2, -2, 2)
        # Malformed future contents and a duplicate future ID have no effect.
        future = Source(None, None, None, 1., None, None, None)
        future_duplicate = Source(None, None, None, 1., None, None, parent.event_id)
        base = issue_counts(prev + [parent], [cell], 1., 2., **args)
        extended = issue_counts(prev + [parent, future, future_duplicate], [cell], 1., 2., **args)
        for arm in ARM_NAMES:
            np.testing.assert_array_equal(base[arm], extended[arm])
        np.testing.assert_array_equal(causal_shape(parent, prev),
                                      causal_shape(parent, prev + [future, future_duplicate]))
        invalid_availability = Source(None, None, None, float("nan"), None, None, None)
        with self.assertRaisesRegex(ValueError, "nonfinite source availability"):
            issue_counts([invalid_availability], [cell], 1., 2., **args)
        with self.assertRaisesRegex(ValueError, "nonfinite source availability"):
            causal_shape(parent, [invalid_availability])


if __name__ == "__main__":
    unittest.main()
