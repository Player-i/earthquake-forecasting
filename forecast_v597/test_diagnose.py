import unittest
from forecast_v596.test_prepare import mock_model
from forecast_v597.diagnose import geometry,summarize
class TestGeometry(unittest.TestCase):
    def test_common_native_canonical_difference(self):
        # Intentionally unparseable synthetic rate proves no arithmetic/parsing.
        p=geometry(mock_model(rate="RATE_IGNORED"))
        q=geometry(mock_model(rate="OTHER_RATE_IGNORED"))
        z=summarize({(1798,-420),(1799,-420)},p,q)
        self.assertTrue(z["PPE_SUP"]["active_bins"]["equal"])
        self.assertEqual(z["PPE"]["native_active_vs_canonical"]["second_only"],1)
        self.assertEqual(z["PPE"]["active_bins"],41)
    def test_all_and_active_are_distinct(self):
        p=geometry(mock_model(flag="0"))
        q=geometry(mock_model(flag="1"))
        z=summarize({(1798,-420)},p,q)
        self.assertTrue(z["PPE_SUP"]["all_bins"]["equal"])
        self.assertFalse(z["PPE_SUP"]["active_bins"]["equal"])
    def test_bad_geometry(self):
        for invalid in (mock_model(flag="2"),mock_model()+mock_model(),mock_model(upper="8.95")):
            with self.assertRaises(ValueError):geometry(invalid)
if __name__=="__main__":unittest.main()
