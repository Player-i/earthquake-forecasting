import unittest
from forecast_v595.audit import blobhash,fetch,tree,validate_source,run,CAT,RAW,source_association
class Tests(unittest.TestCase):
    def test_git_blob(self):self.assertEqual(blobhash(b"hello\n"),"ce013625030ba8dba906f756967f9e9ca394464a")
    def test_no_catalog_request(self):
        rows=[]
        with self.assertRaises(ValueError):fetch(RAW+CAT,rows)
        self.assertEqual(rows,[])
    def test_tree_failure(self):
        for d in ({"sha":"x","truncated":True,"tree":[]},{"sha":"y","truncated":False,"tree":[]}):
            with self.assertRaises(ValueError):tree(d,"x")
    def test_positive_association(self):
        n="ETAS_DROneDayMd295"
        ss="\n".join([f"start_epoch_{n} = csep.utils.time_utils.strptime_to_utc_epoch(str(min(forecast_dates[24])))", f"end_epoch_{n} = csep.utils.time_utils.strptime_to_utc_epoch(str(max(forecast_dates[24])))", f"filters_{n} = [f'origin_time >= {{start_epoch_{n}}}', f'origin_time < {{end_epoch_{n}}}']", "with open ('data/catalogues/catalogue_2007_2018.obj', 'rb') as obj:", f"    catalogue_{n} = pickle.load(obj)", f"catalogue_{n} = catalogue_{n}.filter(filters_{n})"])
        self.assertEqual(source_association(ss),3)
        with self.assertRaises(ValueError):source_association(ss.replace("forecast_dates[24]","forecast_dates[25]"))
    def test_wrong_model_association(self):
        with self.assertRaises(ValueError):source_association("filters_ETAS_DROneDayMd295 = wrong")
    def test_source_failure(self):
        with self.assertRaises(ValueError):validate_source(b"x",b"y")
    def test_all_fail(self):
        def bad(*a,**kw):raise IOError("offline")
        x=run(bad)
        self.assertEqual(x["status"],"blocked")
        self.assertIsNone(x["assessment_score"])
        self.assertFalse(x["catalog_payloads_read"])
