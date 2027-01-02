"""Synthetic source-only fixtures; no real forecast or catalog payloads."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from forecast_v5104 import acquire


class Response(io.BytesIO):
    status = 200
    def __init__(self, data, url, headers):
        super().__init__(data)
        self.url = url
        self.headers = headers
    def geturl(self):
        return self.url


class Opener:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []
    def open(self, req, timeout):
        self.requests.append((req.full_url, req.get_method()))
        return self.responses[req.full_url]


def blob(b):
    return hashlib.sha1(f"blob {len(b)}\0".encode("ascii") + b).hexdigest()


class TestAcquire(unittest.TestCase):
    def fixtures(self):
        b = b"synthetic GEAR data"
        c = b"synthetic GCMT data"
        specs = {
            acquire.GEAR1_NAME: {"url":"https://test.invalid/forecast", "bytes":len(b), "git_blob_sha1":blob(b)},
            acquire.GCMT_NAME: {"url":"https://test.invalid/calibration", "bytes":len(c),
                               "last_modified":"test timestamp","etag":'"test-validator"'},
        }
        responses = {
            specs[acquire.GEAR1_NAME]["url"]: Response(b, specs[acquire.GEAR1_NAME]["url"], {}),
            specs[acquire.GCMT_NAME]["url"]: Response(c, specs[acquire.GCMT_NAME]["url"], {
                "Content-Length":str(len(c)), "Last-Modified":"test timestamp","ETag":'"test-validator"'}),
        }
        return specs, responses

    def test_hash_only_success(self):
        specs, responses = self.fixtures()
        with patch.object(acquire, "SPECS", specs), tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            op = Opener(responses)
            r = acquire.acquire(p/"cache",p/"receipt.json",op)
            self.assertEqual(r["status"],"acquisition_complete")
            self.assertEqual(op.requests,[(s["url"],"GET") for s in specs.values()])
            self.assertFalse(r["calibration_values_read"])
            self.assertFalse(r["rate_values_read"])
            self.assertFalse(r["target_values_read"])
            self.assertIsNone(r["assessment_score"])
            for row in r["records"]:
                f = p/"cache"/row["file"]
                self.assertEqual(acquire.verify_file(f,row)["sha256"],row["sha256"])

    def test_fail_closed_on_stale_http_validator(self):
        specs,responses = self.fixtures()
        responses[specs[acquire.GCMT_NAME]["url"]].headers["ETag"] = '"changed"'
        with patch.object(acquire, "SPECS", specs), tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            r = acquire.acquire(p/"cache",p/"receipt.json",Opener(responses))
            self.assertEqual(r["status"],"blocked")
            self.assertFalse((p/"cache"/acquire.GCMT_NAME).exists())
            self.assertFalse((p/"cache"/(acquire.GCMT_NAME+".part")).exists())
            self.assertIn("ETag",r["error"])
            self.assertEqual(len(r["records"]),2)

    def test_reject_mutated_model_blob_and_extra_bytes(self):
        specs,_ = self.fixtures()
        with patch.object(acquire, "SPECS", specs):
            n=specs[acquire.GEAR1_NAME]["bytes"]
            with self.assertRaisesRegex(ValueError,"blob"):
                acquire.hash_stream(acquire.GEAR1_NAME,io.BytesIO(b"x"*n))
            with self.assertRaisesRegex(ValueError,"exceeds"):
                acquire.hash_stream(acquire.GEAR1_NAME,io.BytesIO(b"x"*(n+1)))
            with self.assertRaisesRegex(ValueError,"length"):
                acquire.hash_stream(acquire.GEAR1_NAME,io.BytesIO(b"x"*(n-1)))

    def test_reject_redirect_and_transport_encoding(self):
        specs,responses=self.fixtures()
        name=acquire.GEAR1_NAME
        r=responses[specs[name]["url"]]
        with patch.object(acquire,"SPECS",specs):
            r.url="https://other.invalid/"
            with self.assertRaisesRegex(ValueError,"redirect"):
                acquire.check_headers(name,r)
            r.url=specs[name]["url"]
            r.headers["Content-Encoding"]="gzip"
            with self.assertRaisesRegex(ValueError,"encoding"):
                acquire.check_headers(name,r)

    def test_no_existing_cache_or_inner_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            with self.assertRaisesRegex(ValueError,"inside"):
                acquire.acquire(p/"cache",p/"cache"/"receipt.json")
            (p/"cache").mkdir()
            with self.assertRaisesRegex(ValueError,"fresh"):
                acquire.acquire(p/"cache",p/"receipt.json")

if __name__ == "__main__":
    unittest.main()
