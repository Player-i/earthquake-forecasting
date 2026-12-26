import unittest
from forecast_v599.diagnose import diagnostic
def raw(rows):
    return ("\t".join("field"+str(i) for i in range(14))+"\n"+"\n".join("\t".join(r) for r in rows)+"\n").encode()
def row(ident,time="20200101000000",lat="-40.0",lon="170",dep="10",mag="5",extra="x"):
    return [ident,time,lat,lon,extra,"a","a","a","a","a","a",mag,"a",dep]
class TestDiagnostic(unittest.TestCase):
    def test_distinct_full_row_and_tuple(self):
        a=row("ID")
        b=row("ID",lat="-40.00",extra="other")
        c=row("ID",mag="6")
        d=row("")
        z=diagnostic(raw([a,a,b,c,d]))
        self.assertEqual(z["nonblank_data_rows"],5)
        self.assertEqual(z["empty_ID_rows"],1)
        self.assertEqual(z["distinct_nonempty_IDs"],1)
        self.assertTrue(z["single_common_nonempty_ID_token"])
        self.assertEqual(z["nonempty_ID_groups_full_row_conflict"],1)
        self.assertEqual(z["nonempty_ID_groups_conflicting_physical_tuple"],1)
        self.assertEqual(z["full_exact_line_groups"]["extra_rows_beyond_one_per_key"],1)
        self.assertEqual(z["physical_tuple_groups"]["extra_rows_beyond_one_per_key"],3)
    def test_malformed_and_equal(self):
        a=row("A")
        z=diagnostic(raw([a,a,row("B",dep="nan"),["short"]]))
        self.assertEqual(z["nonempty_ID_groups_all_rows_identical"],1)
        self.assertEqual(z["nonempty_ID_groups_equal_complete_physical_tuple"],1)
        self.assertEqual(z["physical_numeric_malformed_rows"],1)
        self.assertEqual(z["row_width_mismatches"],1)
        self.assertFalse(z["target_payload_read"])
        self.assertIsNone(z["assessment_score"])
if __name__=="__main__":unittest.main()
