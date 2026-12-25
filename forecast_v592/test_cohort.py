import unittest
from pathlib import Path
from forecast_v592.cohort import cohort
class TestCalendar(unittest.TestCase):
    def test_existing_metadata(self):
        x=cohort(Path("results/v5.88/metadata.json").read_bytes())
        self.assertEqual(x["calendar_days"],456)
        self.assertEqual(x["available_days"]+len(x["missing_days"]),456)
        self.assertEqual(x["eligible_for_issuance_scoring"],0)
        self.assertIsNone(x["assessment_score"])
        self.assertFalse(x["target_values_read"])
    def test_bad_hash(self):
        with self.assertRaises(ValueError):cohort(b"{}")
