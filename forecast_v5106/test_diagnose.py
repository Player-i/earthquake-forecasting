from io import StringIO
import unittest

from forecast_v5106.diagnose import geometry


class GeometryTest(unittest.TestCase):
    def test_skip_rate_and_detect_defects(self):
        raw = """0 1 -1 0 0 40 5.95 6.05 NOT-A-NUMBER 1
0 1 -1 0 0 40 6.05 10 garbage 1
1 2 -1 0 0 70 5.95 6.05 NaN 0
1 2 -1 0 0 70 5.95 6.05 invalid 1
"""
        g=geometry(StringIO(raw))
        self.assertEqual(g["rows"],4)
        self.assertEqual(g["depth_intervals"],[
            {"lower":"0","upper":"40","rows":2},{"lower":"0","upper":"70","rows":2}])
        self.assertEqual(g["source_spatial_cells"],2)
        self.assertEqual(g["duplicate_canonical_depth_mag_rows"],1)
        self.assertEqual(g["cells_missing_observed_depth_mag_pairs"],2)
        self.assertEqual(g["cell_flags"],{"all_active":1,"all_inactive":0,"mixed_or_invalid":1})
        self.assertEqual(g["terminal_magnitude_edges"],[{"lower":"6.05","upper":"10","rows":1}])
        self.assertTrue(g["uniform_positive_square_cells"])
        self.assertTrue(g["width_divides_world_axes"])
        self.assertEqual(g["longitude_alignment_off_cells"],0)
        self.assertNotIn("garbage",repr(g))

    def test_normalization_and_alignment(self):
        g=geometry(StringIO("""-180 -179 0 1 0 40 5 6 x 1
180 181 0 1 0 40 5 6 x 1
-178.5 -177.5 0 1 0 40 5 6 x 0
"""))
        self.assertEqual(g["canonical_alias_cell_count"],1)
        self.assertEqual(g["duplicate_canonical_depth_mag_rows"],1)
        self.assertEqual(g["longitude_alignment_off_cells"],1)
        self.assertEqual(g["latitude_alignment_off_cells"],0)

    def test_invalid_geometry_not_ignored(self):
        for raw in ("1 2 3 4 5 6 7 8 x\n", "NaN 2 3 4 5 6 7 8 x 1\n"):
            with self.assertRaises(ValueError):
                geometry(StringIO(raw))

if __name__=="__main__":
    unittest.main()
