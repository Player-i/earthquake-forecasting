import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from forecast_v574 import provenance as p

G=(12.0362,143.8288,10.,-5.,700.)
T0=p.timestamp("2026-09-29T14:00:00Z")
T1=p.timestamp("2026-10-29T14:00:00Z")


def fixed(width, fields):
    s=[" "]*width
    for a,b,v in fields:
        assert len(v)<=b-a+1
        s[a-1:a-1+len(v)] = v
    return "".join(s)


def bulletin(*, mag="4.0", indicator=" ", mauthor="IDC", oauthor="IDC",
             oid="741", moid="741", time="2026/10/01 08:00:00.00", event_id="932",
             event_type="ke", lat="12.0362", lon="143.8288", depth="20.0", stop=True):
    o=fixed(139,[(1,22,time),(37,44,lat),(46,54,lon),(72,76,depth),
                    (116,117,event_type),(119,127,oauthor),(129,139,oid)])
    m=fixed(41,[(1,5,"mb"),(6,6,indicator),(7,10,mag),(21,29,mauthor),(31,41,moid)])
    header=fixed(83,[(1,5,"Event"),(7,17,event_id),(19,83,"synthetic example")])
    return ("DATA_TYPE BULLETIN ISF2.1\n"+header+"\nDate Time Err OrigID\n"+o+
            "\n(#PRIME)\nMagnitude Err Nsta Author OrigID\n"+m+"\n"+
            ("STOP\n" if stop else "")).encode("ascii")


def xml(*, eid="932", oid="741", mag="3.96", linked=True):
    return f'''<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2">
<eventParameters><event publicID="smi:ISC/event/{eid}"><type>earthquake</type>
<preferredOriginID>smi:ISC/origin/{oid}</preferredOriginID>
<preferredMagnitudeID>mag-1</preferredMagnitudeID>
<origin publicID="smi:ISC/origin/{oid}"><time><value>2026-10-01T08:00:00.004Z</value></time>
<latitude><value>12.03624</value></latitude><longitude><value>143.82882</value></longitude>
<depth><value>20010</value></depth><creationInfo><agencyID>IDC</agencyID></creationInfo></origin>
<magnitude publicID="mag-1"><mag><value>{mag}</value></mag><type>mb</type>
<originID>smi:ISC/origin/{oid if linked else "different"}</originID>
<creationInfo><author>IDC</author></creationInfo></magnitude>
</event></eventParameters></q:quakeml>'''.encode()


class TestProvenance(unittest.TestCase):
    def test_pins_and_query(self):
        x,i,old,g,t0,t1=p.locked()
        self.assertEqual(i,x.replace("format=xml","format=isf2"))
        self.assertEqual(g,G)
        self.assertEqual((t0,t1),(T0,T1))
        self.assertEqual(len(old),64)

    def test_unique_rounding_pair(self):
        aa=p.qualify_isf(p.parse_isf(bulletin()),G,T0,T1)
        n,bb=p.qualify_xml(xml(),G,T0,T1)
        self.assertEqual((len(aa),n,len(bb)),(1,1,1))
        self.assertEqual(p.agree(aa[0],bb[0]),(True,"event-and-origin-ID+precision"))

    def test_bounds_and_author(self):
        for kwargs in ({"mag":"3.9"},{"indicator":"<"},{"mauthor":"ISC"},
                       {"oauthor":"NEIC"},{"event_type":"km"},{"time":"2026/10/29 14:00:00.00"},
                       {"time":"2026/09/29 14:00:00.00"},{"depth":"700.0"},{"lat":"12.5"}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(p.qualify_isf(p.parse_isf(bulletin(**kwargs)),G,T0,T1))

    def test_malformed(self):
        for raw in (b"<html>error</html>",bulletin(moid="wrong"),bulletin(stop=False)):
            with self.assertRaises(ValueError):
                p.parse_isf(raw)

    def test_xml_conflict(self):
        aa=p.qualify_isf(p.parse_isf(bulletin()),G,T0,T1)
        _,bb=p.qualify_xml(xml(eid="999"),G,T0,T1)
        self.assertEqual(p.agree(aa[0],bb[0]),(False,"numeric-ID-conflict"))
        _,bb=p.qualify_xml(xml(mag="4.2"),G,T0,T1)
        self.assertEqual(p.agree(aa[0],bb[0]),(False,"precision-conflict"))
        self.assertFalse(p.qualify_xml(xml(linked=False),G,T0,T1)[1])

    def test_conditional_query_gate(self):
        def fake(url,cache,kind,collect):
            return bulletin(mag="3.9"),{"url":url,"http_status":200,"response_sha256":"not-an-event"}
        with patch.object(p,"collect_one",side_effect=fake) as get:
            out=p.run(Path("/tmp/not-used"),True)
            self.assertEqual(get.call_count,1)
            self.assertFalse(out["paired"])

    def test_dual_query_and_new_vintage(self):
        def fake(url,cache,kind,collect):
            r=bulletin() if kind=="isf2" else xml()
            return r,{"url":url,"http_status":200,"response_sha256":"a"*64}
        with patch.object(p,"collect_one",side_effect=fake) as get:
            out=p.run(Path("/tmp/not-used"),True)
            self.assertEqual(get.call_count,2)
            self.assertTrue(out["paired"])
            self.assertFalse(out["prior_xml_bytes_recovered"])
            self.assertNotIn("smi:ISC",json.dumps(out))

    def test_no_network_on_offline(self):
        with TemporaryDirectory() as d, patch.object(p.urllib.request,"urlopen") as request:
            self.assertEqual(p.run(Path(d),False)["status"],"blocked")
            request.assert_not_called()


if __name__=="__main__":
    unittest.main()
