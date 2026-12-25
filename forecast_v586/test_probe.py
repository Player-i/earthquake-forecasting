import datetime as dt
import json, unittest
from forecast_v586.probe import load_windows, parse_index, cdx_url, Rows, FIELDS
class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.day=dt.date(2026,1,5); self.end=self.day+dt.timedelta(days=28)
        self.url="https://drive.google.com/file/d/example/view"
    def capture(self, stamp="20260105210000", mime="application/octet-stream", status="200", url=None, digest="A"*32):
        return json.dumps([FIELDS,[stamp,url or self.url,status,mime,digest,"100"]]).encode()
    def test_pin(self):
        w=load_windows()
        self.assertEqual(len(w),6); self.assertEqual(sum(len(x["items"]) for x in w.values()),30)
    def test_capture_lead(self):
        x=parse_index(self.capture(),self.url,self.day,self.end,"msg.txt")
        self.assertTrue(x[0]["candidate_payload_receipt_lead"])
    def test_reject_preview_redirect_or_early(self):
        for kw in ({"mime":"text/html"},{"status":"302"},{"stamp":"20260105100000"},{"url":"https://example.com"},{"digest":"-"}):
            x=parse_index(self.capture(**kw),self.url,self.day,self.end,"msg.txt")
            self.assertFalse(x[0]["candidate_payload_receipt_lead"])
    def test_empty_invalid(self):
        self.assertEqual(parse_index(b"[]",self.url,self.day,self.end,"msg.txt"),[])
        with self.assertRaises(ValueError): parse_index(b"[1]",self.url,self.day,self.end,"msg.txt")
    def test_clock_attr_scoped(self):
        p=Rows(["x"]); p.feed('<tr data-id="x" data-modified-time="2026-01-05T20:00Z"><td datetime="foo" data-tooltip="stuff"/></tr><tr data-id="other" datetime="bad"></tr>')
        self.assertEqual(len(p.rows["x"]),2); self.assertNotIn("other",p.rows)
    def test_query(self):
        q=cdx_url(self.url,self.day,self.end)
        self.assertIn("matchType=exact",q); self.assertIn("from=20260105",q)
if __name__=="__main__": unittest.main()
