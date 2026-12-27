import unittest
from urllib.parse import urlparse,parse_qs
from forecast_v596.targets import SOURCES
class Tests(unittest.TestCase):
    def test_fixed_queries(self):
        w=parse_qs(urlparse(SOURCES["targets.csv"]).query);f=parse_qs(urlparse(SOURCES["targets.xml"]).query)
        self.assertEqual(w["maxFeatures"],["20000"])
        self.assertIn("2026-11-01",w["cql_filter"][0])
        self.assertEqual(f["starttime"],["2026-07-01T00:00:00"])
        self.assertEqual(f["endtime"],["2026-11-01T00:00:00"])
        self.assertNotIn("eventtype",f)
        self.assertNotIn("eventtype",w["cql_filter"][0])
        self.assertEqual(f["minmagnitude"],["4.9"])
        self.assertEqual(f["format"],["xml"])
