import unittest

from forecast_v5121.readiness import MATURITY_MS, REQUIRED_EVIDENCE, evaluate_readiness

class ReadinessTests(unittest.TestCase):
    def test_before_deadline_is_not_mature(self):
        result = evaluate_readiness(MATURITY_MS - 1)
        self.assertEqual(result["status"], "not_mature")
        self.assertFalse(result["score_authorized"])

    def test_maturity_without_receipts_remains_blocked(self):
        result = evaluate_readiness(MATURITY_MS, {"issuance_clocks"})
        self.assertEqual(result["status"], "mature_but_missing_evidence")
        self.assertFalse(result["score_authorized"])
        self.assertIn("independent_receipt_chain", result["missing_evidence"])

    def test_complete_metadata_still_requires_authentication(self):
        result = evaluate_readiness(MATURITY_MS, REQUIRED_EVIDENCE)
        self.assertEqual(result["status"],
                         "mature_metadata_only_requires_independent_authentication")
        self.assertFalse(result["score_authorized"])
        self.assertFalse(result["payload_values_accessed"])

    def test_unknown_evidence_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_readiness(MATURITY_MS, {"raw_catalog"})

if __name__ == "__main__":
    unittest.main()
