"""Synthetic bounded-count transport tests; no network or historical data."""
import io
import json
import unittest
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from unittest.mock import Mock

from forecast_v5110 import probe as p


class Response(io.BytesIO):
    status = 200

    def __init__(self, url, payload, headers=None):
        super().__init__(payload)
        self._url = url
        self.headers = headers if headers is not None else {
            "Content-Type": "application/json;charset=utf-8",
            "Content-Length": str(len(payload))}
        self.read_sizes = []

    def geturl(self):
        return self._url

    def read(self, size=-1):
        self.read_sizes.append(size)
        return super().read(size)


class ProbeTest(unittest.TestCase):
    def test_six_exact_aggregate_requests(self):
        specs = list(p.urls())
        self.assertEqual(len(specs), 6)
        self.assertEqual(len({url for _, _, url in specs}), 6)
        for window, mode, url in specs:
            u = urlsplit(url)
            self.assertEqual((u.scheme, u.netloc, u.path),
                             ("https", "earthquake.usgs.gov", "/fdsnws/event/1/count"))
            q = parse_qs(u.query)
            self.assertEqual(q["format"], ["geojson"])
            self.assertEqual(q["producttype"], ["oaf"])
            self.assertEqual(q["starttime"], [p.WINDOWS[window][0]])
            self.assertEqual(q["endtime"], ["2024-10-31T23:59:59.999Z"])
            if mode == "ordinary":
                self.assertNotIn("includedeleted", q)
            else:
                self.assertEqual(q["includedeleted"], [p.MODES[mode]])
            self.assertNotIn("includesuperseded", q)

    def test_success_and_consistency(self):
        opener = Mock()
        counts = iter([30, 32, 2, 4, 5, 1])
        responses = []
        def open_one(req, *, timeout):
            self.assertEqual(req.get_method(), "GET")
            self.assertEqual(timeout, p.TIMEOUT)
            body = json.dumps({"count":next(counts),"maxAllowed":20000}).encode()
            r = Response(req.full_url, body)
            responses.append(r)
            return r
        opener.open.side_effect = open_one
        r = p.probe(opener)
        self.assertEqual(opener.open.call_count, 6)
        self.assertEqual(r["status"], "count_metadata_complete")
        self.assertEqual(r["successful_counts"], 6)
        self.assertFalse(r["event_rows_read"])
        self.assertFalse(r["target_values_read"])
        self.assertIsNone(r["assessment_score"])
        self.assertTrue(r["consistency"]["jan_oct"]["additive_identity"])
        self.assertEqual(r["consistency"]["october"]["with_deleted_minus_ordinary"], 1)
        self.assertTrue(all(r["consistency"]["october_le_jan_oct_by_mode"].values()))
        self.assertTrue(all(x.read_sizes == [p.CAP] for x in responses))

    def test_count_schema_is_strict_and_aggregate(self):
        self.assertEqual(p.parse_count(b'{"count":0,"maxAllowed":20000}')["count"], 0)
        self.assertTrue(p.parse_count(b'{"count":20001,"maxAllowed":20000}')["over_query_limit"])
        bad = (b'{"count":true,"maxAllowed":20000}', b'{"count":-1,"maxAllowed":20000}',
               b'{"count":1.0,"maxAllowed":20000}', b'{"count":1,"maxAllowed":0}',
               b'{"features":[],"metadata":{"count":0}}',
               b'{"count":1,"maxAllowed":20000,"features":[]}',
               b'{"count":1,"maxAllowed":20000,"count":2}', b'[]',
               b'{"count":1}', b'not-json')
        for body in bad:
            with self.subTest(body=body), self.assertRaises((ValueError, TypeError)):
                p.parse_count(body)

    def test_bad_headers_or_redirect_no_body_read(self):
        window, mode, url = next(p.urls())
        body = b'{"count":1,"maxAllowed":20}'
        for changed, headers in (
            (url + "&changed=true", {"Content-Type": "application/json"}),
            (url, {"Content-Type": "text/html"}),
            (url, {"Content-Type": "application/json","Content-Encoding":"gzip"}),
            (url, {"Content-Type": "application/json","Content-Length":str(p.CAP)}),
            (url, {"Content-Type": "application/json","Content-Length":"invalid"})):
            with self.subTest(changed=changed, headers=headers):
                r = Response(changed, body, headers)
                result = p.one(Mock(**{"open.return_value":r}), window, mode, url)
                self.assertEqual(result["status"], "blocked")
                self.assertEqual(r.read_sizes, [])

    def test_unknown_length_bound_and_noncount_redaction(self):
        window, mode, url = next(p.urls())
        for body in (b"x" * (p.CAP+1), b'{"features":[{"id":"SECRET"}]}'):
            r = Response(url, body, {"Content-Type": "application/json"})
            result = p.one(Mock(**{"open.return_value":r}), window, mode, url)
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(r.read_sizes, [p.CAP])
            self.assertNotIn("SECRET", json.dumps(result))
            self.assertNotIn("count", result)
        result = p.one(Mock(**{"open.return_value":Response(url, b"{}", {
            "Content-Type": "application/json","Content-Length":"3"})}), window, mode, url)
        self.assertEqual(result["status"], "blocked")

    def test_http_error_body_never_read(self):
        window, mode, url = next(p.urls())
        payload = Mock()
        exc = HTTPError(url, 503, "SECRET", {}, payload)
        result = p.one(Mock(**{"open.side_effect":exc}), window, mode, url)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["http_status"], 503)
        payload.read.assert_not_called()
        self.assertNotIn("SECRET", json.dumps(result))
        self.assertIsNone(p.NoRedirect().redirect_request())

    def test_unknown_schema_provenance(self):
        opener = Mock()
        opener.open.side_effect = lambda req, *, timeout: Response(req.full_url, b'{"features":[]}')
        r = p.probe(opener)
        self.assertIsNone(r["event_rows_read"])
        self.assertFalse(r["event_records_used"])
        self.assertFalse(r["event_level_endpoint_requested"])
        self.assertEqual(r["successful_counts"], 0)
        self.assertEqual(r["unexpected_body_responses"], 6)

    def test_partial_and_nonadditive_counts_report_truthfully(self):
        rows = [
            {"window":"jan_oct","mode":mode,"status":"ok","count":n}
            for mode, n in zip(p.MODES, (10,8,2))]
        rows.append({"window":"october","mode":"ordinary","status":"blocked"})
        c = p.consistency(rows)
        self.assertFalse(c["jan_oct"]["ordinary_le_with_deleted"])
        self.assertFalse(c["jan_oct"]["additive_identity"])
        self.assertEqual(c["jan_oct"]["with_deleted_minus_ordinary"], -2)
        self.assertIsNone(c["october"])
        self.assertIsNone(c["october_le_jan_oct_by_mode"]["ordinary"])


if __name__ == "__main__":
    unittest.main()
