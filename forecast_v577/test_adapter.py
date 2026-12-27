import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from forecast_v574.test_provenance import bulletin,xml
from forecast_v577 import adapter as a


def wrap(raw):
    # Synthetic data preserves all fixed-width records and STOP.
    message=raw.split(b"\n",1)[1]
    return a.PREAMBLE+message+a.FOOTER


class TestAdapter(unittest.TestCase):
    def test_strip_exact_only(self):
        raw=bulletin()
        cleaned=a.strip_service_wrapper(wrap(raw))
        self.assertEqual(cleaned,b"DATA_TYPE EVENT ISF2.1\n"+raw.split(b"\n",1)[1])
        self.assertEqual(a.p.parse_isf(raw),a.p.parse_isf(cleaned))

    def test_unexpected_framing_rejected(self):
        raw=wrap(bulletin())
        for bad in (raw+b"unrelated", raw.replace(b"ISC Bulletin",b"other"),
                    raw.replace(b"\nSTOP\n",b"\nSTOP\n\nSTOP\n"),
                    raw.replace(b" Austria",b" unknown"),
                    raw.replace(b"Agencies whose ",b""),raw[:-1]):
            with self.subTest(case=len(bad)):
                with self.assertRaises(ValueError):
                    a.strip_service_wrapper(bad)

    def test_no_isf_network_when_missing(self):
        with patch.object(a.p,"collect_one",side_effect=ValueError("missing")) as f:
            out=a.run(Path("/tmp/no-cache"),True)
            self.assertEqual(out["status"],"blocked")
            self.assertEqual(f.call_count,1)
            self.assertEqual(f.call_args.args[-2:],("isf2",False))

    def test_wrong_digest_blocks_xml(self):
        raw=wrap(bulletin())
        with patch.object(a.p,"collect_one",return_value=(raw,{})) as f:
            out=a.run(Path("/tmp/no-cache"),True)
            self.assertFalse(out["isf_cache_authenticated"])
            self.assertEqual(f.call_count,1)

    def mock_run(self,raw):
        def get(url,cache,kind,collect):
            if kind=="isf2":
                return raw,{"url":url,"http_status":200,"response_sha256":sha256(raw).hexdigest(),
                            "n_bytes":len(raw),"retrieved_utc":a.EXPECTED_TIME,"error":""}
            return xml(),{"url":url,"http_status":200,"response_sha256":"a"*64}
        with patch.object(a,"EXPECTED_SHA",sha256(raw).hexdigest()),patch.object(a,"EXPECTED_BYTES",len(raw)),patch.object(a.p,"collect_one",side_effect=get) as f:
            out=a.run(Path("/tmp/no-cache"),True)
            return out,f.call_args_list

    def test_gate_unchanged(self):
        out,calls=self.mock_run(wrap(bulletin(mag="3.9")))
        self.assertTrue(out["isf_cache_authenticated"])
        self.assertTrue(out["service_framing_removed"])
        self.assertEqual(len(calls),1)
        self.assertEqual(out["status"],"ISF attribution not uniquely confirmed")

    def test_positive_gate_gives_only_conditional_xml(self):
        out,calls=self.mock_run(wrap(bulletin()))
        self.assertTrue(out["paired"])
        self.assertEqual(out["status"],"paired fresh vintage")
        self.assertEqual([c.args[-2:] for c in calls],[("isf2",False),("xml",True)])


if __name__=="__main__":
    unittest.main()
