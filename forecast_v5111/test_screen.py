"""Synthetic and gate-only tests; no real event metadata, network or labels."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from forecast_v5111 import screen as s


def p(code="fakeproduct", **kw):
    return {
        "source": "us", "type": "oaf", "code": code,
        "update_ms": s.LATEST_START - s.LEAD_MS,
        "index_ms": s.LATEST_START - s.LEAD_MS, "status": "UPDATE",
        "forecast_sha256": "a" * 64, "forecast_data_sha256": "b" * 64,
        **kw,
    }


def e(id="fakeevent", **kw):
    return {
        "id": id, "aliases": [id + "alias"],
        "origin_ms": s.LATEST_START - s.LEAD_MS - s.EARLIEST_AGE,
        "history_complete": True, "products": [p(id)], **kw,
    }


def metadata(events):
    return {
        "source_count_ledger_sha256": s.COUNT_SHA,
        "discovery": {
            "start_ms": s.ORIGIN_START, "end_ms": s.ORIGIN_END_EXCL - 1,
            "producttype": "oaf", "includedeleted": True,
            "reported_count": len(events), "complete": True, "events": events,
        }
    }


def reservations(aliases=None):
    return {"complete": True, "aliases": ["fakesealed"] if aliases is None else aliases,
            "source_ledger_sha256s": ["c" * 64]}


def _screen_fixture(events, prior=None):
    return s.screen(metadata(events), reservations() if prior is None else prior,
                    expected_count=len(events))


class ScreenTest(unittest.TestCase):
    def test_exact_boundaries_and_early_release(self):
        base = e()
        ans = _screen_fixture([base])
        self.assertEqual(ans["potential_update_products"], 1)
        self.assertEqual(ans["canonical_events_with_potential_updates"], 1)
        self.assertEqual(base["origin_ms"], s.utc_ms("2024-08-02T23:55:00"))
        later = e(origin_ms=base["origin_ms"] + 1)
        self.assertEqual(_screen_fixture([later])["first_update_exclusions"]["age_lt_60d"], 1)
        late_idx = e(products=[p(index_ms=s.LATEST_START - s.LEAD_MS + 1)])
        self.assertEqual(_screen_fixture([late_idx])["first_update_exclusions"]["latest_start_lead_lt_300s"], 1)
        early = e(origin_ms=s.ORIGIN_START,
                  products=[p(update_ms=s.ORIGIN_START + 60 * s.DAY_MS,
                              index_ms=s.ORIGIN_START + 60 * s.DAY_MS)])
        self.assertEqual(_screen_fixture([early])["potential_update_products"], 1)

    def test_causal_clock_and_hash_pair_filters(self):
        products = [p("lateupdate", index_ms=s.LATEST_START - s.LEAD_MS - 1),
                    p("hashmissing", forecast_data_sha256=None),
                    p("hashidentical", forecast_data_sha256="a" * 64),
                    p("otheragency", source="xx"), p("qualifies")]
        ans = _screen_fixture([e(products=products)])
        self.assertEqual(ans["update_products"], 5)
        self.assertEqual(ans["potential_update_products"], 1)
        self.assertEqual(ans["first_update_exclusions"]["index_before_update"], 1)
        self.assertEqual(ans["first_update_exclusions"]["missing_or_nonseparate_hash_pair"], 2)
        self.assertEqual(ans["first_update_exclusions"]["source_not_us"], 1)
        self.assertEqual(sum(ans["first_update_exclusions"].values()), 4)

    def test_delete_and_reserved_alias_never_qualify(self):
        products = [p("fakehold"), p("fakedelete", status="DELETE")]
        ans = _screen_fixture([e("fakehold", products=products)],
                        reservations(["fakeholdalias"]))
        self.assertEqual(ans["prior_alias_reserved_events"], 1)
        self.assertEqual(ans["unreserved_events_with_update"], 0)
        self.assertEqual(ans["delete_products"], 1)
        self.assertEqual(ans["first_update_exclusions"]["prior_alias_reservation"], 1)
        self.assertEqual(ans["potential_update_products"], 0)
        ans2 = _screen_fixture([e(products=[p(status="DELETE")])])
        self.assertEqual(ans2["potential_update_products"], 0)
        self.assertEqual(ans2["update_products"], 0)

    def test_duplicate_events_aliases_or_products_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate_or_ambiguous_event_alias"):
            _screen_fixture([e(), e()])
        with self.assertRaisesRegex(ValueError, "duplicate_or_ambiguous_event_alias"):
            _screen_fixture([e("fake1", aliases=["shared"]), e("fake2", aliases=["shared"])])
        with self.assertRaisesRegex(ValueError, "duplicate_or_ambiguous_product_identity"):
            _screen_fixture([e("fake1", products=[p()]), e("fake2", products=[p()])])
        with self.assertRaisesRegex(ValueError, "duplicate_or_ambiguous_product_identity"):
            _screen_fixture([e(products=[p(), p()])])

    def test_incomplete_history_and_prior_reservation_fail(self):
        with self.assertRaisesRegex(ValueError, "incomplete_historical_product_inventory"):
            _screen_fixture([e(history_complete=False)])
        with self.assertRaisesRegex(ValueError, "incomplete_historical_product_inventory"):
            _screen_fixture([e(products=[])])
        bad = reservations()
        bad["complete"] = False
        with self.assertRaisesRegex(ValueError, "incomplete_prior_reservation_assertion"):
            _screen_fixture([e()], bad)
        bad = reservations([])
        with self.assertRaisesRegex(ValueError, "empty_prior_alias_inventory"):
            _screen_fixture([e()], bad)
        bad = reservations()
        bad["source_ledger_sha256s"] = []
        with self.assertRaisesRegex(ValueError, "invalid_prior_reservation_provenance"):
            _screen_fixture([e()], bad)

    def test_frozen_scope_and_strict_schema(self):
        for origin in (s.ORIGIN_START - 1, s.ORIGIN_END_EXCL):
            with self.assertRaisesRegex(ValueError, "origin_outside_frozen_discovery_bounds"):
                _screen_fixture([e(origin_ms=origin)])
        self.assertEqual(_screen_fixture([e(origin_ms=s.ORIGIN_START)])["canonical_events"], 1)
        self.assertEqual(_screen_fixture([e(origin_ms=s.ORIGIN_END_EXCL - 1)])["canonical_events"], 1)
        with self.assertRaisesRegex(ValueError, "discovery_count_or_inventory_mismatch"):
            s.screen(metadata([e()]), reservations())  # concrete default stays 131
        with self.assertRaisesRegex(ValueError, "invalid_event_metadata_schema"):
            _screen_fixture([e(magnitude=3.0)])
        with self.assertRaisesRegex(ValueError, "invalid_product_metadata_schema"):
            _screen_fixture([e(products=[p(probabilities=[0.2])])])
        with self.assertRaisesRegex(ValueError, "invalid_product_clock"):
            _screen_fixture([e(products=[p(update_ms=True)])])
        with self.assertRaisesRegex(ValueError, "invalid_published_hash_metadata"):
            _screen_fixture([e(products=[p(forecast_data_sha256="invalid")])])
        m = metadata([e()])
        m["discovery"]["includedeleted"] = False
        with self.assertRaisesRegex(ValueError, "invalid_discovery_parameters"):
            s.screen(m, reservations(), expected_count=1)

    def test_only_aggregate_output_no_assessment_claims(self):
        ans = _screen_fixture([e()])
        rendered = json.dumps(ans)
        self.assertNotIn("fakeevent", rendered)
        self.assertNotIn("fakeproduct", rendered)
        self.assertNotIn("a" * 64, rendered)
        self.assertFalse(ans["historical_original_issuance_verified"])
        self.assertFalse(ans["exact_original_window_start_verified"])
        self.assertFalse(ans["full_score_eligibility_verified"])
        self.assertIsNone(ans["assessment_score"])

    def test_missing_lock_fails_before_any_input_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(s, "external", side_effect=AssertionError("inputs touched")):
                ans = s.run(root / "notread1", root / "notread2", root / "missing-lock")
            self.assertEqual(ans["error_code"], "missing_precommitted_authorized_input_lock")
            self.assertFalse(ans["metadata_bytes_read"])
            self.assertFalse(ans["prior_reservation_bytes_read"])
            self.assertFalse(ans["metadata_values_read"])

    def test_both_hashes_verified_before_metadata_parse(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            meta = root / "metadata.json"
            prior = root / "prior.json"
            lock_path = root / "lock.json"
            meta.write_bytes(b"not json, intentionally")
            prior.write_bytes(b"not json, intentionally 2")
            lock = {
                "source_count_ledger_sha256": s.COUNT_SHA,
                "metadata_authorized": True, "prior_reservation_provenance_complete": True,
                "metadata_sha256": hashlib.sha256(meta.read_bytes()).hexdigest(),
                "prior_reservations_sha256": "d" * 64,
            }
            lock_path.write_text(json.dumps(lock))
            ans = s.run(meta, prior, lock_path)
            self.assertEqual(ans["error_code"], "prior_reservation_input_hash_mismatch")
            self.assertTrue(ans["metadata_bytes_read"])
            self.assertTrue(ans["prior_reservation_bytes_read"])
            self.assertFalse(ans["metadata_values_read"])
            self.assertFalse(ans["prior_reservation_values_read"])

    def test_json_duplicate_keys_and_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate_json_key"):
            s.strict_loads(b'{"a":1,"a":2}')
        with self.assertRaisesRegex(ValueError, "nonfinite_json"):
            s.strict_loads(b'{"a":NaN}')


if __name__ == "__main__":
    unittest.main()
