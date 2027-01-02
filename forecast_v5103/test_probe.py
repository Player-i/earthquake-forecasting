import unittest
from forecast_v5103.probe import probe,URLS
class Response:
    status=200
    def __enter__(self):return self
    def __exit__(self,*a):return False
    def read(self,*a):raise AssertionError("payload must not be read")
class Opener:
    def __init__(self):self.calls=[]
    def open(self,req,timeout):
        assert req.get_method()=="HEAD";self.calls.append(req.full_url);return Response()
class TestProbe(unittest.TestCase):
    def test_head_only_even_success_is_not_release_proof(self):
        o=Opener();r=probe(o)
        self.assertEqual(tuple(o.calls),URLS)
        self.assertEqual(r["status"],"blocked")
        self.assertIsNone(r["assessment_score"])
        self.assertFalse(r["historical_original_issuance_verified"])
        self.assertFalse(r["forecast_values_read"])
