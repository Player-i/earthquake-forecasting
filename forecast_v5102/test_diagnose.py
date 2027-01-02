from datetime import datetime,timezone
from decimal import Decimal as D
import unittest

from forecast_v5100.verify import Report
from forecast_v5102.diagnose import aggregate


def report(number, day=1, lon="180.02", magnitude="5.0", eventtype="earthquake"):
    return Report(f"2026p{number:06d}",datetime(2026,7,day,tzinfo=timezone.utc),
                  D(lon),D("-41.02"),D("10"),D(magnitude),eventtype,"local")


class TestAggregate(unittest.TestCase):
    def test_empty_wfs(self):
        cells={(1800,-411)}
        a=aggregate([], [report(1),report(2,magnitude="4.94")],cells)
        self.assertEqual((a["wfs_rows"],a["fdsn_rows"],a["fdsn_selected"]), (0,2,1))
        self.assertFalse(a["exact_membership_concordance"])

    def test_coordinate_and_day(self):
        cells={(1800,-411),(1801,-411)}
        w=[report(1),report(2),report(3)]
        f=[report(1),report(2,day=2),report(3,lon="180.11"),report(4)]
        a=aggregate(w,f,cells)
        self.assertEqual([a[k] for k in ("common_selected_ids","common_selected_ids_matching_utc_day",
                         "common_selected_ids_matching_native_bin","common_selected_ids_matching_utc_day_and_native_bin")],[3,2,2,1])
        self.assertFalse(a["exact_membership_concordance"])
        self.assertTrue(aggregate(w,w,cells)["exact_membership_concordance"])
        self.assertNotIn("2026p000001",str(a))

    def test_duplicate_fails(self):
        with self.assertRaises(ValueError):
            aggregate([report(1),report(1)],[],{(1800,-411)})
