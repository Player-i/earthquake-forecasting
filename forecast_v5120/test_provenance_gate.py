import unittest

from forecast_v5120.provenance_gate import validate_manifest

H = "a" * 64

def row(**overrides):
    d = dict(
        source="us", product_type="oaf", code="e1", status="UPDATE",
        update_ms=100_000, index_ms=700_000, public_receipt_ms=600_000,
        forecast_sha256=H, forecast_data_sha256="b" * 64,
        original_start_ms=1_000_000, original_end_ms=1_001_000,
        catalog_cutoff_ms=600_000, source_metadata_sha256="c" * 64,
        aliases_sha256=H, geometry_sha256="d" * 64, cells_sha256="e" * 64,
        receipt_evidence_sha256="f" * 64,
        receipt_evidence_kind="immutable_archive_receipt",
        receipt_evidence_source="authorized_snapshot",
    )
    d.update(overrides)
    return d

class GateTests(unittest.TestCase):
    def kw(self):
        return dict(assessment_start_ms=1_000_000, assessment_end_ms=1_002_000,
                    expected_prior_aliases_sha256=H,
                    expected_geometry_sha256="d" * 64,
                    expected_cells_sha256="e" * 64)

    def test_matching_metadata_is_still_not_eligible(self):
        result = validate_manifest([row()], **self.kw())
        self.assertEqual(result["accepted_count"], 1)
        self.assertFalse(result["physical_overlap_cleared"])
        self.assertIsNone(result["assessment_score"])
        self.assertFalse(result["public_receipt_authenticated"])

    def test_mismatched_provenance_rejected(self):
        result = validate_manifest([row(aliases_sha256="9" * 64)], **self.kw())
        self.assertEqual(result["accepted_count"], 0)
        self.assertEqual(result["rejected"]["provenance"], 1)

    def test_receipt_lead_and_catalog_cutoff(self):
        bad_rows = (
            dict(public_receipt_ms=700_001),
            dict(public_receipt_ms=700_001, index_ms=600_000),
            dict(index_ms=800_001),
            dict(catalog_cutoff_ms=600_001, index_ms=600_000),
        )
        for bad in bad_rows:
            self.assertEqual(validate_manifest([row(**bad)], **self.kw())["accepted_count"], 0)

    def test_payload_or_duplicate_rejected(self):
        result = validate_manifest([row(), row()], **self.kw())
        self.assertEqual(result["rejected"]["duplicate"], 1)
        result = validate_manifest([dict(row(), probability=.2)], **self.kw())
        self.assertEqual(result["rejected"]["malformed"], 1)

if __name__ == "__main__":
    unittest.main()
