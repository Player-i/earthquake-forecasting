import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from urllib.parse import parse_qs, urlparse

from forecast_v5102 import targets as t


def digest(b): return hashlib.sha256(b).hexdigest()


def ledger(path, data):
    path.write_text(json.dumps(data))
    return digest(path.read_bytes())


class Response(io.BytesIO):
    status = 200
    headers = {}


class TestRepair(unittest.TestCase):
    # Independent service control (nonassessment 2024-01-01 <= UTC < 2024-02-01,
    # WFS1.0.0, M>=4.9, maxFeatures=20000): quoted earthquake literal returned
    # a 282-byte CSV header (zero rows); documented unquoted literal 494 bytes
    # (one row); unfiltered 9954 bytes (42 rows: one earthquake, 41 outside
    # of network interest). Full timestamps and date-only UTC yielded same
    # aggregate results. No assessment rows accessed for that control.

    def test_exact_query(self):
        c = parse_qs(urlparse(t.WFS).query)["cql_filter"]
        self.assertEqual(c, ["origintime>='2026-07-01' AND origintime<'2026-11-01' AND magnitude>=4.9 AND eventtype=earthquake"])
        self.assertEqual(t.FDSN, t.old.FDSN)
        self.assertNotEqual(t.WFS, t.old.WFS)

    def scenario(self, root, bad=False):
        old_cache = root / "old"; old_cache.mkdir()
        cache = root / "new"; out = root / "out.json"
        # Existing source verifier used with a tiny, wholly synthetic pinned artifact.
        name = t.source.ROLLINS_NAME
        b = b"synthetic preferred source bytes"
        spec = len(b), hashlib.md5(b).hexdigest(), digest(b), hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
        (old_cache/name).write_bytes(b)
        a = root/"a.json"; f = root/"f.json"; old_t = root/"t.json"
        ar = {"file":name,"url":t.source.paths(name)[0],"status":"ok","bytes":spec[0],
              "md5":spec[1],"sha256":spec[2],"git_blob_sha1":spec[3]}
        ah = ledger(a,{"status":"acquisition_complete","rate_values_read":False,"calibration_values_read":False,
                       "target_values_read":False,"records":[ar]})
        fh = ledger(f,{"status":"forecast_gate_passed","source_ledger_sha256":ah,"target_values_read":False})
        records=[]
        for key,payload in [("targets.csv",b"old synthetic WFS"),("targets.xml",b"old synthetic FDSN")]:
            (old_cache/key).write_bytes(payload+(b"!" if bad and key=="targets.xml" else b""))
            records.append({"file":key,"url":t.old.SOURCES[key],"status":"ok","http_status":200,"bytes":len(payload),"sha256":digest(payload)})
        th=ledger(old_t,{"status":"acquisition_complete","source_ledger_sha256":ah,
                         "forecast_ledger_sha256":fh,"target_values_parsed":False,"records":records})
        opener=Mock();opener.open.return_value=Response(b"new synthetic WFS")
        with patch.dict(t.source.SPECS,{name:spec},clear=True), patch.multiple(t,SOURCE_LEDGER_SHA256=ah,
             FORECAST_LEDGER_SHA256=fh,OLD_TARGET_LEDGER_SHA256=th), patch("urllib.request.build_opener",return_value=opener):
            result=t.run(old_cache,cache,a,f,old_t,out)
        self.assertEqual(json.loads(out.read_text()),result)
        if bad:
            self.assertEqual(result["status"],"blocked")
            self.assertFalse(opener.open.called)
            self.assertFalse(cache.exists())
        else:
            self.assertEqual(result["status"],"acquisition_complete")
            self.assertTrue(result["old_WFS_receipt_verified"])
            self.assertTrue(result["source_copy_verified"])
            self.assertFalse(result["FDSN_refetched"])
            self.assertFalse(result["target_values_parsed"])
            self.assertEqual(result["records"][0],records[1])
            self.assertEqual(result["prior_target_ledger_sha256"],th)
            self.assertEqual(result["old_target_ledger_sha256"],th)
            self.assertEqual((cache/"targets.xml").read_bytes(),(old_cache/"targets.xml").read_bytes())
            self.assertEqual((cache/name).read_bytes(),b)
            self.assertEqual((cache/"targets.csv").read_bytes(),b"new synthetic WFS")
            self.assertEqual((old_cache/"targets.csv").read_bytes(),b"old synthetic WFS")
            self.assertEqual(opener.open.call_count,1)
            self.assertEqual(opener.open.call_args[0][0].full_url,t.WFS)

    def test_success(self):
        with tempfile.TemporaryDirectory() as d:self.scenario(Path(d))

    def test_tampered_fdsn_blocks_before_network(self):
        with tempfile.TemporaryDirectory() as d:self.scenario(Path(d),bad=True)

if __name__ == "__main__": unittest.main()
