"""Synthetic-only tests; opener always mocked and no real catalog data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from forecast_v5110.test_probe import Response
from forecast_v5112 import probe as p


class ProbeTest(unittest.TestCase):
    def test_exact_derived_ceiling_and_three_urls(self):
        self.assertEqual(p.END, "2024-08-02T23:55:00.000Z")
        rows = list(p.urls())
        self.assertEqual(len(rows), 3)
        for window, mode, url in rows:
            self.assertEqual(window, p.WINDOW)
            u = urlsplit(url)
            self.assertEqual((u.scheme, u.netloc, u.path),
                             ("https", "earthquake.usgs.gov", "/fdsnws/event/1/count"))
            params = parse_qs(u.query)
            expected = {"format": ["geojson"], "producttype": ["oaf"],
                        "starttime": [p.START], "endtime": [p.END]}
            if mode != "ordinary":
                expected["includedeleted"] = [p.v110.MODES[mode]]
            self.assertEqual(params, expected)

    def test_pinned_receipt_gate_precedes_transport(self):
        opener = Mock()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "receipt.json"
            for payload in (None, b'{}', b'{"count":131}'):
                if payload is not None:
                    path.write_bytes(payload)
                r = p.probe(opener, receipt_path=path)
                self.assertEqual(r["status"], "blocked")
                self.assertEqual(r["stage"], "prior_receipt_gate")
                self.assertEqual(r["requests_attempted"], 0)
        opener.open.assert_not_called()

    def test_valid_synthetic_receipt_and_three_bounded_counts(self):
        full = {"ordinary": 2, "with_deleted": 10, "deleted_only": 1}
        synthetic = {"status": "count_metadata_complete", "successful_counts": 6,
                     "requests_attempted": 6, "event_rows_read": False,
                     "forecast_values_read": False, "target_values_read": False,
                     "assessment_score": None, "records": [
                         {"window":"jan_oct","mode":mode,"status":"ok","count":n}
                         for mode, n in full.items()]}
        opener = Mock()
        counts = iter([1, 7, 1])
        responses = []
        def fake(req, *, timeout):
            self.assertEqual(timeout, p.v110.TIMEOUT)
            self.assertEqual(req.get_method(), "GET")
            r = Response(req.full_url, json.dumps({"count":next(counts), "maxAllowed":20000}).encode())
            responses.append(r)
            return r
        opener.open.side_effect = fake
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "receipt.json"
            raw = json.dumps(synthetic).encode()
            path.write_bytes(raw)
            with patch.object(p, "RECEIPT_SHA256", hashlib.sha256(raw).hexdigest()), \
                 patch.object(p, "PIN_COUNTS", full):
                self.assertEqual(p.prior_counts(path), full)
                r = p.probe(opener, receipt_path=path)
        self.assertEqual(opener.open.call_count, 3)
        self.assertTrue(all(x.read_sizes == [p.v110.CAP] for x in responses))
        self.assertEqual(r["status"], "count_metadata_complete")
        self.assertEqual(r["comparisons"]["with_deleted_current_origin_proxy_age_ceiling_count"], 7)
        self.assertEqual(r["comparisons"]["with_deleted_non_atomic_prior_full_minus_age_count"], 3)
        self.assertAlmostEqual(r["comparisons"]["with_deleted_non_atomic_age_fraction_of_prior_count"], .7)
        self.assertIsNone(r["assessment_score"])
        self.assertFalse(r["event_level_endpoint_requested"])

    def test_non_nested_or_partial_results_no_inferred_comparable_fraction(self):
        rows = [{"mode":"ordinary","status":"blocked"},
                {"mode":"with_deleted","status":"ok","count":15},
                {"mode":"deleted_only","status":"ok","count":0}]
        result = p.compare(rows, {"ordinary":0,"with_deleted":10,"deleted_only":0})
        self.assertFalse(result["age_window_counts_le_prior_full_window_by_mode"]["with_deleted"])
        self.assertIsNone(result["with_deleted_non_atomic_age_fraction_of_prior_count"])
        self.assertIsNone(result["with_deleted_non_atomic_prior_full_minus_age_count"])
        self.assertEqual(result["with_deleted_current_origin_proxy_age_ceiling_count"], 15)
        self.assertFalse(result["all_mode_counts_available"])

    def test_reject_malformed_count_body(self):
        opener = Mock()
        opener.open.side_effect = lambda req, **kwargs: Response(req.full_url, b'{"features":[]}')
        with patch.object(p, "prior_counts", return_value={"ordinary":0,"with_deleted":10,"deleted_only":0}):
            r = p.probe(opener)
        self.assertEqual(opener.open.call_count, 3)
        self.assertEqual(r["status"], "blocked")
        self.assertIsNone(r["event_rows_read"])
        self.assertFalse(r["event_records_used"])
        self.assertEqual(r["unexpected_body_responses"], 3)


if __name__ == "__main__":
    unittest.main()
