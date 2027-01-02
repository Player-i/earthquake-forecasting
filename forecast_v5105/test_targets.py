import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from forecast_v5105 import targets as t


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ledger(path, data):
    path.write_text(json.dumps(data))
    return sha(path.read_bytes())


class Response(io.BytesIO):
    status = 200

    def __init__(self, payload, headers=None):
        super().__init__(payload)
        self.headers = headers or {"Content-Length": str(len(payload)), "ETag": '"synthetic"',
                                   "Last-Modified": "Fri, 01 Jan 2025 00:00:00 GMT"}

    def geturl(self):
        return t.URL


class TestTargets(unittest.TestCase):
    def scenario(self, root, alteration=None):
        src = root / "source"
        src.mkdir()
        cache = root / "target"
        out = root / "out.json"
        a = root / "acquisition.json"
        f = root / "forecast.json"
        m = root / "metadata.json"
        source_bytes = b"synthetic source"
        name = t.source.GEAR1_NAME
        source_blob = hashlib.sha1(f"blob {len(source_bytes)}\0".encode("ascii") + source_bytes).hexdigest()
        (src / name).write_bytes(source_bytes + (b"!" if alteration == "source_bytes" else b""))
        url = t.source.SPECS[name]["url"]
        spec = {"url": url, "bytes": len(source_bytes), "git_blob_sha1": source_blob}
        ah = ledger(a, {"status": "acquisition_complete", "rate_values_read": False,
                        "calibration_values_read": False, "target_values_read": False,
                        "assessment_score": None, "records": [{"file": name, "status": "ok",
                         "url": url, "final_url": url, "http_status": 200, "bytes": len(source_bytes),
                         "sha256": sha(source_bytes), "git_blob_sha1": source_blob}]})
        fh = ledger(f, {"status": "forecast_gate_passed", "source_ledger_sha256": ah,
                        "target_values_read": alteration == "forecast_gate", "assessment_score": None})
        payload = b"chiefly synthetic target"
        response = Response(payload)
        row = dict(t.headers_of(response), file=t.NAME, url=t.URL, status="ok")
        mh = ledger(m, {"status": "blocked" if alteration == "metadata_gate" else "metadata_complete",
                        "stage": "await_target_metadata_ledger_commit",
                        "target_payload_fetched": False, "target_values_parsed": False,
                        "target_values_read": False, "assessment_score": None, "records": [row]})
        if alteration == "forecast_hash":
            fh = "f"*64
        elif alteration == "metadata_hash":
            mh = "f"*64
        elif alteration == "changed_etag":
            response.headers["ETag"] = '"changed"'
        elif alteration == "overlong":
            response = Response(payload + b"!", response.headers)
        elif alteration == "short":
            response = Response(payload[:-1], response.headers)
        op = Mock()
        op.open.return_value = response
        with patch.dict(t.source.SPECS, {name: spec}, clear=True), patch.object(t, "SOURCE_LEDGER_SHA256", ah):
            result = t.run(src, cache, a, f, fh, m, mh, out, op)
        self.assertEqual(json.loads(out.read_text()), result)
        self.assertFalse(result["target_values_parsed"])
        self.assertFalse(result["target_values_read"])
        self.assertIsNone(result["assessment_score"])
        if alteration is None:
            self.assertEqual(result["status"], "acquisition_complete")
            self.assertTrue(result["source_cache_verified"])
            self.assertEqual(op.open.call_args.args[0].get_method(), "GET")
            self.assertEqual(op.open.call_args.args[0].full_url, t.URL)
            self.assertEqual(t.verify_target(cache/t.NAME, result["records"][0]), cache/t.NAME)
            self.assertEqual((cache/t.NAME).read_bytes(), payload)
            self.assertEqual((src/name).read_bytes(), source_bytes)
            with (cache/t.NAME).open("ab") as g:
                g.write(b"!")
            with self.assertRaises(ValueError):
                t.verify_target(cache/t.NAME, result["records"][0])
        else:
            self.assertEqual(result["status"], "blocked")
            self.assertFalse((cache/t.NAME).exists())
            self.assertFalse((cache/(t.NAME + ".part")).exists())
            if alteration in ("source_bytes", "forecast_gate", "forecast_hash", "metadata_gate", "metadata_hash"):
                self.assertFalse(op.open.called)
                self.assertFalse(cache.exists())

    def test_success(self):
        with tempfile.TemporaryDirectory() as d:
            self.scenario(Path(d))

    def test_gate_and_transport_failures(self):
        for change in ("source_bytes", "forecast_gate", "forecast_hash", "metadata_gate",
                       "metadata_hash", "changed_etag", "overlong", "short"):
            with self.subTest(change=change):
                with tempfile.TemporaryDirectory() as d:
                    self.scenario(Path(d), change)

    def test_head_does_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            r = Response(b"synthetic target")
            r.read = Mock(side_effect=AssertionError("HEAD must not read"))
            op = Mock(); op.open.return_value = r
            result = t.head(Path(d)/"head.json", op)
            self.assertEqual(result["status"], "metadata_complete")
            self.assertEqual(op.open.call_args.args[0].get_method(), "HEAD")
            self.assertFalse(r.read.called)
            self.assertFalse(result["target_payload_fetched"])

    def test_head_unavailable(self):
        with tempfile.TemporaryDirectory() as d:
            op = Mock()
            op.open.side_effect = t.urllib.error.HTTPError(t.URL, 503, "unavailable", {}, None)
            result = t.head(Path(d)/"head.json", op)
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["records"][0]["http_status"], 503)
            self.assertFalse(result["target_payload_fetched"])

    def test_head_rejects_weak_or_missing_validators(self):
        for key, value in (("ETag", 'W/"weak"'), ("ETag", None), ("Last-Modified", None),
                           ("Content-Length", "0"), ("Content-Length", None)):
            with self.subTest(key=key, value=value):
                with tempfile.TemporaryDirectory() as d:
                    r = Response(b"synthetic")
                    r.headers[key] = value
                    r.read = Mock(side_effect=AssertionError("unexpected read"))
                    op = Mock(); op.open.return_value = r
                    self.assertEqual(t.head(Path(d)/"head.json", op)["status"], "blocked")
                    self.assertFalse(r.read.called)


if __name__ == "__main__":
    unittest.main()
