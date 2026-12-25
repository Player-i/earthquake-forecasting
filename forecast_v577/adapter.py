"""Exact known service framing adapter for the digest-locked V5.74 payload."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from xml.etree import ElementTree as ET

from forecast_v574 import provenance as p

EXPECTED_SHA="935a8768afe376e191c85e3ce1c0c0720be492eb92fe2dad9cdac3cd24d6edf3"
EXPECTED_TIME="2026-12-23T13:19:14.514934+00:00"
EXPECTED_BYTES=699
PREAMBLE=b"DATA_TYPE EVENT ISF2.1\nISC Bulletin\n"
STOP=b"\nSTOP\n"
FOOTER=(b"\nAgencies whose data contributed towards the results of this search:"
        b"\n\n IDC       International Data Centre, CTBTO                                                 Austria\n")


def strip_service_wrapper(raw):
    """Strictly remove the two exactly diagnosed service wrapper records."""
    if not raw.startswith(PREAMBLE) or raw.count(STOP)!=1:
        raise ValueError("unexpected ISC service framing")
    core,footer=raw[len(PREAMBLE):].split(STOP)
    if footer!=FOOTER or not core:
        raise ValueError("unexpected ISC contribution footer")
    return b"DATA_TYPE EVENT ISF2.1\n"+core+STOP


def validate_cache(raw,r,url):
    if (len(raw)!=EXPECTED_BYTES or sha256(raw).hexdigest()!=EXPECTED_SHA
            or r.get("url")!=url or r.get("http_status")!=200
            or r.get("n_bytes")!=EXPECTED_BYTES or r.get("response_sha256")!=EXPECTED_SHA
            or r.get("retrieved_utc")!=EXPECTED_TIME or r.get("error")!=""):
        raise ValueError("V5.74 original raw cache not authenticated")


def run(cache,collect):
    xmlurl,isfurl,old,g,t0,t1=p.locked()
    out={"vid":p.VID,"prior_xml_sha256":old,"status":"blocked",
         "isf_events":None,"isf_qualifying_pairs":None,"xml_events":None,
         "xml_qualifying_pairs":None,"paired":False,"matching_rule":None,
         "prior_xml_bytes_recovered":None,"requests":{},"error":"",
         "isf_cache_authenticated":False,"service_framing_removed":False}
    try:
        raw,r=p.collect_one(isfurl,cache,"isf2",False) # prohibit refetch
        out["requests"]["isf2"]=r
        validate_cache(raw,r,isfurl)
        out["isf_cache_authenticated"]=True
        body=strip_service_wrapper(raw)
        out["service_framing_removed"]=True
        ev=p.parse_isf(body)
        aa=p.qualify_isf(ev,g,t0,t1)
        out.update(isf_events=len(ev),isf_qualifying_pairs=len(aa))
        if len(ev)!=1 or len(aa)!=1:
            out["status"]="ISF attribution not uniquely confirmed"
            return out
        raw,r=p.collect_one(xmlurl,cache,"xml",collect) # original V5.74 conditional follow-up
        out["requests"]["xml"]=r
        if r["http_status"]!=200 or not raw or len(raw)>16_000_000:
            raise ValueError("incomplete XML acquisition")
        out["prior_xml_bytes_recovered"]=r["response_sha256"]==old
        n,bb=p.qualify_xml(raw,g,t0,t1)
        out.update(xml_events=n,xml_qualifying_pairs=len(bb))
        if n!=1 or len(bb)!=1:
            out["status"]="XML attribution not uniquely confirmed"
            return out
        ok,rule=p.agree(aa[0],bb[0])
        out.update(paired=ok,matching_rule=rule,
                   status="paired exact old XML" if ok and out["prior_xml_bytes_recovered"]
                   else "paired fresh vintage" if ok else "cross-format disagreement")
    except (ValueError,KeyError,OSError,ET.ParseError,UnicodeError) as exc:
        out["error"]=type(exc).__name__
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--collect",action="store_true",help="only permit gated XML acquisition")
    a=ap.parse_args()
    cache=a.cache.resolve()
    if p.ROOT==cache or p.ROOT in cache.parents:
        raise ValueError("raw cache must be outside research workspace")
    out=run(cache,a.collect)
    with a.output.open("x") as f:
        json.dump(out,f,sort_keys=True,indent=2)
        f.write("\n")
    print(out["status"],"paired=",out["paired"])


if __name__=="__main__":
    main()
