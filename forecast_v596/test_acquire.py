import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from forecast_v596.acquire import external,paths,verify,acquire,SPECS,ROOT
import hashlib,json
class TestSource(unittest.TestCase):
 def test_paths(self):
  self.assertEqual(len(paths("nz5yrppe_c.dat")),3)
  self.assertEqual(len(paths("nz.testing.nodes.dat")),1)
  with self.assertRaises(ValueError): paths("catalog.csv")
 def test_digest_contract(self):
  b=b"demo"
  with patch.dict(SPECS,{"demo":(len(b),hashlib.md5(b).hexdigest(),hashlib.sha1(b"blob 4\0"+b).hexdigest())}):
   self.assertEqual(verify("demo",b)["sha256"],hashlib.sha256(b).hexdigest())
   with self.assertRaises(ValueError): verify("demo",b"xxxx")
   with self.assertRaises(ValueError): verify("demo",b"x")
 def test_external(self):
  with self.assertRaises(ValueError): external(ROOT/"cache")
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/".git").mkdir()
   with self.assertRaises(ValueError): external(p/"cache")
 def test_failed_access_has_ledger(self):
  with tempfile.TemporaryDirectory() as d, patch("urllib.request.urlopen",side_effect=OSError("offline")):
   p=Path(d);x=acquire(p/"cache",p/"result.json")
   self.assertEqual(x["status"],"blocked")
   self.assertFalse(x["target_values_read"])
   self.assertEqual(len(x["records"]),3)
   self.assertEqual(json.loads((p/"result.json").read_text()),x)
