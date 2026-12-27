import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from forecast_v5100.acquire import (
    SPECS, ROLLINS_NAME, ROLLINS_URL, acquire, hash_stream, paths, verify_file,
)
from forecast_v596.acquire import ROOT


def spec(b):
    return len(b), hashlib.md5(b).hexdigest(), hashlib.sha256(b).hexdigest(), hashlib.sha1(
        f"blob {len(b)}\0".encode("ascii") + b
    ).hexdigest()


class Response(io.BytesIO):
    status = 200

    def __init__(self, data, url):
        super().__init__(data)
        self.url = url
        self.headers = {"Content-Length": str(len(data))}

    def geturl(self):
        return self.url


class TestSource(unittest.TestCase):
    def test_source_contract(self):
        self.assertEqual(len(SPECS), 4)
        self.assertEqual(SPECS[ROLLINS_NAME][0], 98944409)
        self.assertEqual(paths(ROLLINS_NAME)[0], ROLLINS_URL)
        self.assertEqual(len(paths("nz5yrppe_c.dat")), 3)
        with self.assertRaises(ValueError):
            paths("GeoNet_catalog2021.txt")

    def test_hash_stream(self):
        payload = b"abc"
        with patch.dict(SPECS, {"test": spec(payload)}):
            dst = io.BytesIO()
            result = hash_stream("test", io.BytesIO(payload), dst)
            self.assertEqual(result["sha256"], spec(payload)[2])
            self.assertEqual(result["git_blob_sha1"], spec(payload)[3])
            self.assertEqual(dst.getvalue(), payload)
            for bad in [b"abcd", b"ab", b"abd"]:
                with self.assertRaises(ValueError):
                    hash_stream("test", io.BytesIO(bad))

    def test_success_and_verification(self):
        payload = b"arbitrary synthetic bytes; no actual catalog"
        with tempfile.TemporaryDirectory() as d, patch.dict(SPECS, {ROLLINS_NAME: spec(payload)}, clear=True), patch(
            "urllib.request.urlopen", return_value=Response(payload, ROLLINS_URL)
        ):
            p = Path(d)
            result = acquire(p / "cache", p / "receipt.json")
            self.assertEqual(result["status"], "acquisition_complete")
            self.assertFalse(result["calibration_values_read"])
            self.assertFalse(result["rate_values_read"])
            self.assertFalse(result["target_values_read"])
            self.assertEqual(json.loads((p / "receipt.json").read_text()), result)
            source = p / "cache" / ROLLINS_NAME
            self.assertEqual(verify_file(source)["sha256"], spec(payload)[2])
            source.write_bytes(payload[:-1] + b"!")
            with self.assertRaises(ValueError):
                verify_file(source)

    def test_source_failure_no_partial_bytes(self):
        with tempfile.TemporaryDirectory() as d, patch("urllib.request.urlopen", side_effect=OSError("offline")):
            p = Path(d)
            result = acquire(p / "cache", p / "receipt.json")
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["target_values_read"])
            self.assertEqual(len(result["records"]), 2)
            self.assertEqual(list((p / "cache").iterdir()), [])
            self.assertEqual(json.loads((p / "receipt.json").read_text()), result)

    def test_external(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with self.assertRaises(ValueError):
                acquire(ROOT / "cache", p / "receipt.json")
            with self.assertRaises(ValueError):
                acquire(p / "cache", p / "cache" / "receipt.json")
            (p / ".git").mkdir()
            with self.assertRaises(ValueError):
                acquire(p / "cache", p / "receipt.json")


if __name__ == "__main__":
    unittest.main()
