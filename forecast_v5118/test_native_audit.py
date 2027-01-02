import unittest
from forecast_v5118.native_audit import validate_manifest

H = "a" * 64


def row(**overrides):
    d = dict(source="us", product_type="oaf", code="e1", status="UPDATE",
             update_ms=100_000, index_ms=500_000, forecast_sha256=H,
             forecast_data_sha256="b" * 64, original_start_ms=1_000_000,
             original_end_ms=1_001_000, catalog_cutoff_ms=900_000,
             source_metadata_sha256="c" * 64, aliases_sha256="d" * 64,
             geometry_sha256="e" * 64, cells_sha256="f" * 64,
             receipt_sha256="0" * 64)
    d.update(overrides)
    return d


class NativeAuditTests(unittest.TestCase):
    def test_synthetic_eligible_metadata_only(self):
        r = validate_manifest([row()], assessment_start_ms=1_000_000,
                              assessment_end_ms=1_002_000, prior_aliases_sha256=H,
                              required_source_receipt_sha256=H)
        self.assertEqual(r["accepted_count"], 1)
        self.assertIsNone(r["assessment_score"])
        self.assertFalse(r["payload_values_accessed"])

    def test_window_and_duplicate_rejected(self):
        r = validate_manifest([row(), row()], assessment_start_ms=1_000_000,
                              assessment_end_ms=1_002_000, prior_aliases_sha256=H,
                              required_source_receipt_sha256=H)
        self.assertEqual(r["accepted_count"], 1)
        self.assertEqual(r["rejected"]["duplicate"], 1)
        r = validate_manifest([row(original_start_ms=900_000, index_ms=500_000)], assessment_start_ms=1_000_000,
                              assessment_end_ms=1_002_000, prior_aliases_sha256=H,
                              required_source_receipt_sha256=H)
        self.assertEqual(r["rejected"]["window"], 1)

    def test_noncausal_and_missing_hash_rejected(self):
        for bad in (dict(index_ms=800_001), dict(forecast_sha256="bad"),
                    dict(status="DELETE"), dict(catalog_cutoff_ms=1_000_001)):
            r = validate_manifest([row(**bad)], assessment_start_ms=1_000_000,
                                  assessment_end_ms=1_002_000, prior_aliases_sha256=H,
                                  required_source_receipt_sha256=H)
            self.assertEqual(r["accepted_count"], 0)

    def test_payload_fields_rejected(self):
        d = row(probability=.2)
        r = validate_manifest([d], assessment_start_ms=1_000_000,
                              assessment_end_ms=1_002_000, prior_aliases_sha256=H,
                              required_source_receipt_sha256=H)
        self.assertEqual(r["rejected"]["malformed"], 1)


if __name__ == "__main__":
    unittest.main()
