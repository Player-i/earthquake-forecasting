import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from decimal import DecimalException

from forecast_v5100.acquire import ROLLINS_COLUMNS
from forecast_v5101.calibration import calibration_count, UNKNOWN_CATEGORIES

ACTIVE = {(1799, -400), (1800, -400)}


def row(y, **kw):
    a = dict(id=f"e{y}", eventtype="earthquake", year=y, month=1, day=1, hour=0, min=0,
             sec="0.1", lat_GN="-40", lon_GN="179.95", depth_GN="39.999", mag_GN="4.95")
    a.update(kw)
    return a


def years():
    return [row(y) for y in range(2014, 2022)]


def fixture(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROLLINS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return p


class TestCalibration(unittest.TestCase):
    def run_rows(self, rows):
        with TemporaryDirectory() as d:
            return calibration_count(fixture(Path(d) / "synthetic.csv", rows), ACTIVE)

    def test_confirmed_cohort_exact_support(self):
        n, by, coverage, diagnostic = self.run_rows(years() + [
            row(2013), row(2022),
            row(2014, id="wrap", lon_GN="-180", mag_GN="9.9", eventtype="EarthQuake"),
            row(2014, id="nonquake", eventtype="quarry blast", lon_GN=""),
            row(2014, id="outside", lon_GN="179.89"),
            row(2014, id="deep", depth_GN="40"),
            row(2014, id="small", mag_GN="4.9499"),
        ])
        self.assertEqual((n, by["2014"], coverage["2014"]), (9, 2, 5))
        self.assertEqual(diagnostic["unknown_type_rows_added_to_primary"], 0)
        self.assertEqual(diagnostic["row_addition_sensitivity_count"], n)

    def test_partition_and_sensitivity(self):
        n, by, coverage, diagnostic = self.run_rows(years() + [
            row(2014, id="u1", eventtype=""),
            row(2014, id="u1", eventtype="UnKnown"),
            row(2015, id="e2014", eventtype="unknown"),
            row(2014, id="u2", eventtype="NaN", depth_GN="40"),
            row(2014, id="u3", eventtype="none", mag_GN=""),
            row(2014, id="u4", eventtype="NA", day="35"),
            row(2014, id="", eventtype="null"),
            row("", id="u5", eventtype="unknown"),
            row(2023, id="u6", eventtype="unknown"),
            row(2014, id="u7", eventtype="quarry blast"),
        ])
        self.assertEqual(n, 8)
        self.assertEqual(coverage["2014"], 1)
        self.assertEqual(set(diagnostic["unknown_or_missing_type_by_year"]["2014"]), set(UNKNOWN_CATEGORIES))
        self.assertEqual(diagnostic["unknown_or_missing_type_by_year"]["2014"], dict(zip(
            UNKNOWN_CATEGORIES, (2, 1, 1, 1, 1)
        )))
        self.assertEqual(diagnostic["unknown_or_missing_type_rows_in_calibration_years"], 7)
        self.assertEqual(diagnostic["unknown_or_missing_type_invalid_year_rows_archive_scope"], 1)
        self.assertEqual(diagnostic["unknown_or_missing_type_valid_year_outside_calibration_rows"], 1)
        self.assertEqual(diagnostic["unknown_physically_eligible_distinct_valid_ids"], 2)
        self.assertEqual(diagnostic["unknown_physically_eligible_repeated_id_excess_rows"], 1)
        self.assertEqual(diagnostic["unknown_physically_eligible_rows_shared_with_confirmed_eligible_id"], 1)
        self.assertEqual(diagnostic["valid_preferred_in_support_only_sensitivity_count"], 11)
        # 3 physically eligible + 3 unresolved in-period + 1 unresolved-year.
        self.assertEqual(diagnostic["hypothetical_extra_rows"], 7)
        self.assertEqual(diagnostic["row_addition_sensitivity_count"], 15)
        self.assertFalse(diagnostic["row_addition_sensitivity_is_true_earthquake_upper_bound"])
        self.assertFalse(diagnostic["raw_events_or_identifiers_emitted"])
        self.assertEqual(diagnostic["unknown_type_rows_added_to_primary"], 0)

    def test_strict_confirmed_failure(self):
        for extra in (row(2014), row(2014, id="?", mag_GN="nan"),
                      row(2014, id="?", sec="60"), row(2014, id=""),
                      row(2014, id="?", lon_GN=""), row(2014, id="?", day="0")):
            with self.subTest(extra=extra), self.assertRaises((ValueError, DecimalException)):
                self.run_rows(years() + [extra])
        with self.assertRaisesRegex(ValueError, "missing eligible calibration year"):
            self.run_rows(years()[:-1])

    def test_unknown_bad_geometry_or_calendar_not_primary_failure(self):
        n, _, _, diagnostic = self.run_rows(years() + [
            row(2014, id="unknown1", eventtype="", lon_GN="361"),
            row(2014, id="unknown2", eventtype="", sec="60"),
            row("2.5", id="unknown3", eventtype=""),
        ])
        self.assertEqual(n, 8)
        self.assertEqual(diagnostic["unknown_or_missing_type_by_year"]["2014"]["invalid_or_missing_preferred"], 1)
        self.assertEqual(diagnostic["unknown_or_missing_type_by_year"]["2014"]["invalid_or_missing_calendar"], 1)
        self.assertEqual(diagnostic["unknown_or_missing_type_invalid_year_rows_archive_scope"], 1)
        self.assertEqual(diagnostic["hypothetical_extra_rows"], 3)
        self.assertEqual(diagnostic["row_addition_sensitivity_count"], 11)


if __name__ == "__main__":
    unittest.main()
