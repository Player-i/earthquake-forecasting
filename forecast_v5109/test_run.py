"""Frozen receipt, sequencing and end-to-end synthetic reporting gate tests."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from forecast_v5108 import prepare
from forecast_v5108.test_ndk import record
from forecast_v5109 import run, score


class RunTest(unittest.TestCase):
    def test_exact_metadata_maturity(self):
        pin = run.frozen_metadata()
        self.assertEqual(pin["content_length"], "74115")
        self.assertEqual(pin["last_modified"], "Fri, 07 Mar 2025 16:30:47 GMT")

    def test_source_missing_stops_before_target(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            state = {}
            with patch.object(run, "verify_acquisition") as target:
                with self.assertRaisesRegex(ValueError, "missing pinned"):
                    run.evaluate(path, path / "not_read", state)
                target.assert_not_called()
            self.assertEqual(state["stage"], "source_forecast_reproduction")

    def test_reproduce_entire_forecast_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for name in prepare.acquire.SPECS:
                (path / name).write_text("synthetic")
            expected = json.loads(run.FORECAST_LEDGER.read_bytes())
            a = {"baseline": {}, "candidate": {}, "quarter": {}}
            actual = dict(expected, calibration_reports=165)
            with patch.object(run.targets, "verify_source") as identity, \
                 patch.object(prepare, "prepare", return_value=(None, a, actual)) as reproduce:
                with self.assertRaisesRegex(ValueError, "differs from V5.108"):
                    run.source_gate(path)
                identity.assert_called_once()
                reproduce.assert_called_once()
            with patch.object(run.targets, "verify_source"), \
                 patch.object(prepare, "prepare", return_value=(None, a, expected)):
                self.assertEqual(run.source_gate(path)[2], expected)

    def test_receipt_lock_missing_stops_hash(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            with patch.object(run, "TARGET_LOCK", path / "missing"), \
                 patch.object(run.targets, "verify_target") as target:
                with self.assertRaisesRegex(ValueError, "hash lock absent"):
                    run.verify_acquisition(path / "target", run.frozen_metadata())
                target.assert_not_called()

    def test_receipt_pin_hash_and_metadata(self):
        pin = run.frozen_metadata()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            receipt = path / "receipt.json"
            lock = path / "lock.json"
            info = {"status": "acquisition_complete", "stage": "await_target_ledger_commit",
                    "source_ledger_sha256": run.SOURCE_SHA, "forecast_ledger_sha256": run.FORECAST_SHA,
                    "metadata_ledger_sha256": run.METADATA_SHA, "source_cache_verified": True,
                    "target_values_read": False, "target_values_parsed": False,
                    "assessment_score": None, "records": [dict(pin)]}
            def save():
                receipt.write_text(json.dumps(info))
                h = hashlib.sha256(receipt.read_bytes()).hexdigest()
                lock.write_text(json.dumps({"target_receipt_sha256": h}))
                return h
            sha = save()
            with patch.object(run, "TARGET_LOCK", lock), patch.object(run, "TARGET_RECEIPT", receipt), \
                 patch.object(run.targets, "verify_target", return_value=path / "synthetic.ndk") as v:
                self.assertEqual(run.verify_acquisition(path / "synthetic.ndk", pin)[1], sha)
                v.assert_called_once()
                receipt.write_text(receipt.read_text() + " ")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    run.verify_acquisition(path / "synthetic.ndk", pin)
                info["records"][0]["etag"] = '"changed"'
                save()
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run.verify_acquisition(path / "synthetic.ndk", pin)
                v.assert_called_once()

    def test_target_counts_month_and_support(self):
        # Synthetic marked record fixture, not any source/catalog row.
        k = (0, 0, 0)
        grid = Mock()
        grid.key.return_value = k
        arms = {name: {k: 1.0} for name in ("baseline", "quarter", "candidate")}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.ndk"
            first = record(when="2024/11/01", event_id="C202411010120A", solution="S-20250307000000",
                           time="01:20:60.0")
            last = record(when="2024/11/30", event_id="C202411300120A", solution="S-20250307000000")
            p.write_text(first + last, encoding="ascii")
            days, reporting = run.target_counts(p, grid, arms)
            self.assertEqual(len(days), 30)
            self.assertEqual(days[0], Counter({k: 1}))
            self.assertEqual(days[-1], Counter({k: 1}))
            self.assertEqual(sum(bool(row) for row in days), 2)
            self.assertEqual(reporting["reference_clock_same_day_carry_records"], 1)
            arms["candidate"][k] = 0
            with self.assertRaisesRegex(ValueError, "positive common support"):
                run.target_counts(p, grid, arms)
            p.write_text(record(when="2024/12/01", event_id="C202412010120A", solution="S-20250307000000"))
            with self.assertRaisesRegex(ValueError, "outside declared source bounds"):
                run.target_counts(p, grid, arms)

    def test_verify_both_references_and_unreported(self):
        k = (0, 0, 0)
        j = (60_000_000, 0, 0)
        arms = {"baseline": {k: .4, j: .6}, "quarter": {k: .5, j: .5},
                "candidate": {k: .6, j: .4}}
        for days in ([{k: 2}, {j: 1}] + [{} for _ in range(28)], [{} for _ in range(30)]):
            p = score.compute(arms, days, .1, width=2_000_000)
            a = run.independently_verify(p, arms, days, .1)
            self.assertTrue(a["baseline_reference"]["verified"])
            self.assertTrue(a["quarter_reference"]["verified"])
            p["candidate_vs_quarter"]["delta_joint"] += 0.01
            with self.assertRaisesRegex(ValueError, "independent Decimal aggregate mismatch"):
                run.independently_verify(p, arms, days, .1)

    def test_error_redacts_locator(self):
        self.assertEqual(run.blocked_error(ValueError("NDK record 987: arbitrary secret")),
                         "strict NDK source validation failed (record information withheld)")
        self.assertNotIn("secret", run.blocked_error(RuntimeError("secret")))


if __name__ == "__main__":
    unittest.main()
