import unittest
from pathlib import Path
from unittest.mock import patch
from forecast_v593.inventory import classify,inventory,run
from forecast_v579 import acquire as old

class Tests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify("models/daily.hdf5"),"forecast_like_name")
        self.assertEqual(classify("logs/receipt.json"),"receipt_like_name")
        self.assertEqual(classify("CATALOG.txt"),"catalog_like_name")
        self.assertEqual(classify("tutorial.ipynb"),"other")
    def test_reject_unauthenticated_tail(self):
        with self.assertRaises(old.AcquisitionError):inventory(b"x"*old.TAIL_SIZE)
    def test_simulated_pinned_dir(self):
        tail=b"x"*old.TAIL_SIZE
        with patch.object(old,"TAIL_SHA256",old.sha256(tail)),patch.object(old,"parse_directory",return_value=({old.MEMBER.name:old.MEMBER},(1,2))):
            x=inventory(tail)
        self.assertEqual(x["member_count"],1)
        self.assertFalse(x["receipt_evidence_authenticated"])
    def test_blocked_source(self):
        class Bad:
            requests=1; bytes_read=0
            def head(self):raise RuntimeError("404")
            def read(self,*a):raise AssertionError("no body")
        x=run(Bad(),Path("results/v5.88/metadata.json").read_bytes())
        self.assertEqual(x["status"],"blocked")
        self.assertIsNone(x["assessment_score"])
        self.assertFalse(x["target_values_read"])
