import unittest
from forecast_v5119.provenance_gate import validate_manifest
H="a"*64
def row(**overrides):
    d=dict(source="us",product_type="oaf",code="e1",status="UPDATE",update_ms=100_000,
      index_ms=700_000,public_receipt_ms=600_000,forecast_sha256=H,forecast_data_sha256="b"*64,
      original_start_ms=1_000_000,original_end_ms=1_001_000,catalog_cutoff_ms=900_000,
      source_metadata_sha256="c"*64,aliases_sha256=H,geometry_sha256="d"*64,cells_sha256="e"*64)
    d.update(overrides);return d
class GateTests(unittest.TestCase):
  def kw(self): return dict(assessment_start_ms=1_000_000,assessment_end_ms=1_002_000,
      expected_prior_aliases_sha256=H,expected_geometry_sha256="d"*64,expected_cells_sha256="e"*64)
  def test_matching_provenance_is_still_not_eligible(self):
    r=validate_manifest([row()],**self.kw());self.assertEqual(r["accepted_count"],1)
    self.assertFalse(r["physical_overlap_cleared"]);self.assertIsNone(r["assessment_score"])
  def test_mismatched_provenance_rejected(self):
    r=validate_manifest([row(aliases_sha256="f"*64)],**self.kw());self.assertEqual(r["accepted_count"],0)
    self.assertEqual(r["rejected"]["provenance"],1)
  def test_receipt_and_lead(self):
    for bad in (dict(public_receipt_ms=700_001),dict(public_receipt_ms=700_001,index_ms=600_000),dict(index_ms=800_001)):
      self.assertEqual(validate_manifest([row(**bad)],**self.kw())["accepted_count"],0)
  def test_payload_or_duplicate_rejected(self):
    r=validate_manifest([row(),row()],**self.kw());self.assertEqual(r["rejected"]["duplicate"],1)
    r=validate_manifest([dict(row(),probability=.2)],**self.kw());self.assertEqual(r["rejected"]["malformed"],1)
if __name__=="__main__":unittest.main()
