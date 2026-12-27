"""Synthetic checks for spherical arcs and the PB2002 fixed-width fields."""

from io import StringIO
import unittest

import numpy as np
import pandas as pd

from globalbench.plate import enrich


def _step(lon0, lat0, lon1, lat1, kind):
    return (f"   1  XX-YY {lon0:8.3f} {lat0:7.3f} {lon1:8.3f} {lat1:7.3f}"
            f"  99.0  90  10.0 180   -8.0   -6.0   -100 260 :{kind}*\n")


class PlateTest(unittest.TestCase):
    def test_date_line_arc_and_endpoint(self):
        frame = pd.DataFrame({"lat": [1, 0, 0], "lon": [-180, -178.5, 180]})
        table = StringIO(_step(179.5, 0, -179.5, 0, "SUB"))
        result = enrich(frame, table)
        np.testing.assert_allclose(result.border, [111.12, 111.12, 0], atol=1e-8)
        np.testing.assert_array_equal(result.loc[0, ["speed", "convergence", "shear"]],
                                      [10, 8, -6])
        self.assertEqual(list(frame), ["lat", "lon"])

    def test_arc_can_win_with_a_more_distant_midpoint(self):
        table = StringIO(_step(0, 0, 0.9, 0, "SUB") + _step(0, 0.2, 0.1, 0.2, "CTF"))
        frame = pd.DataFrame({"lat": [0.01], "lon": [0.02]})
        result = enrich(frame, table)
        self.assertAlmostEqual(result.border[0], 1.1112)
        self.assertEqual(result.subduction[0], 1)

    def test_polar_arc_and_class_flags(self):
        kinds = ["SUB", "CTF", "OTF", "OSR", "CRB", "CCB", "OCB"]
        table = _step(0, 89.6, 180, 89.6, kinds[0])
        table += "".join(_step(i, 0, i + 0.5, 0, k) for i, k in enumerate(kinds[1:]))
        frame = pd.DataFrame({"lat": [90] + [0] * 6,
                              "lon": [90] + [i + 0.25 for i in range(6)]})
        result = enrich(frame, StringIO(table))
        np.testing.assert_allclose(result.border, 0, atol=1e-8)
        np.testing.assert_array_equal(result.subduction, [1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(result["transform"], [0, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(result.spreading, [0, 0, 0, 1, 1, 0, 0])

    def test_ties_use_first_step_in_file(self):
        table = (_step(0, 0, 0.5, 0, "SUB") + _step(0.5, 0, 0, 0, "OTF")
                 + _step(0.5, 0, 1, 0, "OSR"))
        frame = pd.DataFrame({"lat": [0.5, 0], "lon": [0.25, 0.5]})
        result = enrich(frame, StringIO(table))
        np.testing.assert_array_equal(result.subduction, [1, 1])
