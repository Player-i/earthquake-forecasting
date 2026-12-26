"""Standard-library source provenance audit. No requests until --collect."""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit, parse_qs
import urllib.request
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
VID = "us7000tgb6/1790689098552"
PINS = {
    "results/v5.73/access.csv": "84c61371b1489d9a95b34bb6e0615505329a32f7dc41765f98d5da5537049952",
    "results/v5.73/classes.csv": "d1d903d3a0b72578ccd121ec05b3db95439a5cef6a7efe410d1e0598ce7b65dd",
    "results/v5.64/manifest.csv": "03fdd66ef898a0cee72140deec989043b2493fee784a0bb0a9beb517f4cd3ece",
}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def pinned(path):
    p = ROOT/path
    if sha256(p.read_bytes()).hexdigest() != PINS[path]:
        raise ValueError("prior ledger mismatch")
    with p.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["vid"] == VID]
    if len(rows) != 1:
        raise ValueError("VID missing/duplicate")
    return rows[0]


def locked():
    a = pinned("results/v5.73/access.csv")
    c = pinned("results/v5.73/classes.csv")
    m = pinned("results/v5.64/manifest.csv")
    url = a["url"]
    u = urlsplit(url)
    p = parse_qs(u.query)
    if (u.scheme != "https" or u.netloc != "www.isc.ac.uk" or
            u.path != "/fdsnws/event/1/query" or p.get("format") != ["xml"]
            or url.count("format=xml") != 1 or
            a["status"] != "ok" or a["http_status"] != "200" or
            float(c["original_class"]) != 0 or c["n_events"] != "1" or
            c["preferred_class"] != "2"):
        raise ValueError("unexpected prior query or class")
    g = tuple(float(m[k]) for k in (
        "reg_lat", "reg_lon", "reg_radius", "min_depth", "max_depth"))
    return url, url.replace("format=xml", "format=isf2"), a["response_sha256"], g, int(m["t0"]), int(m["t1"])


def numeric(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("non-finite")
    return x


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    d = dt-EPOCH
    return (d.days*86400+d.seconds)*1000+d.microseconds/1000


def timestamp_isf(value):
    return timestamp(value.replace("/", "-", 2).replace(" ", "T", 1))


def field(line, start, end):
    """One-based inclusive fixed columns."""
    return line[start-1:end].strip()


def origin_line(s):
    if len(s) < 129:
        raise ValueError("short ISF origin")
    return {
        "oid": field(s,129,139), "author": field(s,119,127),
        "type": field(s,116,117), "time": timestamp_isf(s[:22]),
        "lat": numeric(field(s,37,44)), "lon": numeric(field(s,46,54)),
        "depth": numeric(field(s,72,76)),
    }


def mag_line(s):
    if len(s) < 31:
        raise ValueError("short ISF magnitude")
    return {
        "oid": field(s,31,41), "author": field(s,21,29),
        "type": field(s,1,5), "indicator": field(s,6,6),
        "mag": numeric(field(s,7,10)),
    }


def parse_isf(raw):
    """Parsed rows are only internal; never serialize records to Git."""
    events = {}
    state = ""
    current = None
    stopped = False
    for line in raw.decode("ascii").splitlines():
        s = line.strip()
        if not s:
            continue
        if stopped:
            raise ValueError("unexpected data after STOP")
        if s.startswith(("DATA_TYPE ", "BEGIN ", "MSG_TYPE ", "MSG_ID ", "REF_ID ")):
            if current is not None:
                raise ValueError("unexpected message header")
            continue
        if s == "STOP":
            stopped = True
            continue
        if s.startswith("Event "):
            eid = field(line,7,17)
            if not eid or eid in events:
                raise ValueError("missing/duplicate ISF event")
            current = events[eid] = {"origins": {}, "mags": []}
            state = ""
        elif s.startswith(("(", "#")):
            # Prime marker matters for residuals, not necessarily preferred
            # magnitude. Do not infer preferred from ordering or comment.
            continue
        elif s.startswith("Date ") and "OrigID" in s:
            if current is None:
                raise ValueError("origin header before event")
            state = "origin"
        elif s.startswith("Magnitude") and "OrigID" in s:
            if current is None:
                raise ValueError("magnitude header before event")
            state = "mag"
        elif state == "origin" and re.match(r"^\d{4}/\d{2}/\d{2}", line):
            o = origin_line(line)
            if not o["oid"] or o["oid"] in current["origins"]:
                raise ValueError("missing/duplicate ISF origin ID")
            current["origins"][o["oid"]] = o
        elif state == "mag":
            current["mags"].append(mag_line(line))
        else:
            # Includes HTML, service failures, unsupported/phase block.
            raise ValueError("unrecognized ISF content")
    if not stopped:
        raise ValueError("missing STOP terminator")
    for e in events.values():
        if not e["origins"] or any(m["oid"] not in e["origins"] for m in e["mags"]):
            raise ValueError("unresolved ISF origin link")
    if not events:
        raise ValueError("empty ISF bulletin")
    return events


def distance(lat, lon, clat, clon):
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("invalid coordinates")
    a,b=math.radians(lat), math.radians(clat)
    h=math.sin((a-b)/2)**2+math.cos(a)*math.cos(b)*math.sin(math.radians(lon-clon)/2)**2
    return math.degrees(2*math.asin(math.sqrt(min(1.,max(0.,h)))))*111.12


def inside(o, g, t0, t1, rounded=False):
    clat,clon,r,lo,hi = g
    # Sum of both angular coordinate half-ULPs upper-bounds displacement.
    d=distance(o["lat"],o["lon"],clat,clon)
    td=5 if rounded else 0
    sd=0.0001*111.12 if rounded else 0
    zd=.05 if rounded else 0
    return (t0 <= o["time"]-td and o["time"]+td<t1 and
            lo<=o["depth"]-zd and o["depth"]+zd<=hi and d+sd<=r)


def qualify_isf(events, g, t0, t1):
    candidates = []
    for eid,e in events.items():
        for m in e["mags"]:
            o=e["origins"][m["oid"]]
            if (o["author"].upper()=="IDC" and m["author"].upper()=="IDC"
                    and m["type"].lower()=="mb" and not m["indicator"]
                    and o["type"].lower() in {"ke","se","fe","de","uk","u",""}
                    and Decimal(str(m["mag"]))-Decimal(".05")>=Decimal("3.95")
                    and inside(o,g,t0,t1,rounded=True)):
                candidates.append((eid,o,m))
    return candidates


def local(n):
    return n.tag.rsplit("}",1)[-1]


def children(node, name):
    return [n for n in node if local(n)==name]


def child(node, name):
    opts=children(node,name)
    if len(opts)!=1:
        raise ValueError("missing/duplicate XML field")
    return opts[0]


def xtext(n,*path):
    for key in path:
        n=child(n,key)
    return (n.text or "").strip()


def indexed(ns):
    out={}
    for n in ns:
        ident=n.get("publicID","")
        if not ident or ident in out:
            raise ValueError("missing/duplicate XML ID")
        out[ident]=n
    return out


def qualify_xml(raw,g,t0,t1):
    root=ET.fromstring(raw)
    if local(root)!="quakeml":
        raise ValueError("not QuakeML")
    events=indexed(children(child(root,"eventParameters"),"event"))
    candidates=[]
    for eid,e in events.items():
        type_nodes=children(e,"type")
        if len(type_nodes)>1:
            raise ValueError("duplicate type")
        typ=(type_nodes[0].text or "").strip().lower() if type_nodes else ""
        if typ not in {"earthquake","","unknown","not reported"}:
            continue
        origins=indexed(children(e,"origin"))
        mags=indexed(children(e,"magnitude"))
        oid=xtext(e,"preferredOriginID")
        mid=xtext(e,"preferredMagnitudeID")
        on,mn=origins[oid],mags[mid]
        # A preferred magnitude tied to some other origin is not this report.
        if xtext(mn,"originID")!=oid:
            continue
        o={"oid":oid,"author":xtext(on,"creationInfo","agencyID"),
           "type":typ,"time":timestamp(xtext(on,"time","value")),
           "lat":numeric(xtext(on,"latitude","value")),"lon":numeric(xtext(on,"longitude","value")),
           "depth":numeric(xtext(on,"depth","value"))/1000}
        m={"oid":oid,"author":xtext(mn,"creationInfo","author"),
           "type":xtext(mn,"type"),"mag":numeric(xtext(mn,"mag","value"))}
        if (o["author"].upper()=="IDC" and m["author"].upper()=="IDC"
                and m["type"].lower()=="mb" and m["mag"]>=3.95 and inside(o,g,t0,t1)):
            candidates.append((eid,o,m))
    return len(events),candidates


def trailing_id(s):
    if s.isdecimal():
        return s.lstrip("0") or "0"
    m=re.search(r"(?:/|=)([0-9]+)$",s)
    return (m.group(1).lstrip("0") or "0") if m else None


def agree(a,b):
    # A contradiction in exposed numeric IDs is fatal even when parameters
    # resemble each other. If IDs are opaque, unique precision pairing alone.
    eid1,o1,m1=a
    eid2,o2,m2=b
    equal_numeric=0
    for left,right in ((eid1,eid2),(o1["oid"],o2["oid"])):
        l,r=trailing_id(left),trailing_id(right)
        if l is not None and r is not None:
            if l!=r:
                return False,"numeric-ID-conflict"
            equal_numeric+=1
    vals=(("time",5),("lat",.00005),("lon",.00005),("depth",.05))
    if (any(abs(o1[k]-o2[k])>tol+1e-9 for k,tol in vals) or
            abs(m1["mag"]-m2["mag"])>.05+1e-9):
        return False,"precision-conflict"
    return True, ("event-and-origin-ID+precision" if equal_numeric==2 else "unique-precision+available-IDs")


def collect_one(url,cache,kind,collect):
    body=cache/(kind+".raw")
    meta=cache/(kind+".json")
    if body.exists() or meta.exists():
        if not body.exists() or not meta.exists():
            raise ValueError("incomplete cache")
        raw=body.read_bytes()
        r=json.loads(meta.read_text())
        if r["url"]!=url or r["response_sha256"]!=sha256(raw).hexdigest() or r["n_bytes"]!=len(raw):
            raise ValueError("cache mismatch")
        return raw,r
    if not collect:
        raise ValueError("no cached payload")
    raw=b""
    r={"url":url,"http_status":0,"retrieved_utc":"","n_bytes":0,"response_sha256":"","error":""}
    try:
        with urllib.request.urlopen(url,timeout=45) as response:
            raw=response.read(16_000_001)
            r["http_status"]=response.status
    except Exception as exc:
        # Persist only error classification/status, never raw event in errors.
        r["error"]=type(exc).__name__
        r["http_status"]=getattr(exc,"code",0)
    r.update(retrieved_utc=datetime.now(timezone.utc).isoformat(),
             n_bytes=len(raw),response_sha256=sha256(raw).hexdigest())
    with body.open("xb") as f:
        f.write(raw)
    with meta.open("x") as f:
        json.dump(r,f,sort_keys=True)
    return raw,r


def run(cache,collect):
    xmlurl,isfurl,old,g,t0,t1=locked()
    out={"vid":VID,"prior_xml_sha256":old,"status":"blocked",
         "isf_events":None,"isf_qualifying_pairs":None,"xml_events":None,
         "xml_qualifying_pairs":None,"paired":False,"matching_rule":None,
         "prior_xml_bytes_recovered":None,"requests":{},"error":""}
    try:
        raw,r=collect_one(isfurl,cache,"isf2",collect)
        out["requests"]["isf2"]=r
        if r["http_status"]!=200 or not raw or len(raw)>16_000_000:
            raise ValueError("incomplete ISF acquisition")
        ev=parse_isf(raw)
        aa=qualify_isf(ev,g,t0,t1)
        out.update(isf_events=len(ev),isf_qualifying_pairs=len(aa))
        if len(ev)!=1 or len(aa)!=1:
            out["status"]="ISF attribution not uniquely confirmed"
            return out
        raw,r=collect_one(xmlurl,cache,"xml",collect)
        out["requests"]["xml"]=r
        if r["http_status"]!=200 or not raw or len(raw)>16_000_000:
            raise ValueError("incomplete XML acquisition")
        out["prior_xml_bytes_recovered"]=r["response_sha256"]==old
        n,bb=qualify_xml(raw,g,t0,t1)
        out.update(xml_events=n,xml_qualifying_pairs=len(bb))
        if n!=1 or len(bb)!=1:
            out["status"]="XML attribution not uniquely confirmed"
            return out
        ok,rule=agree(aa[0],bb[0])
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
    ap.add_argument("--collect",action="store_true")
    a=ap.parse_args()
    cache=a.cache.resolve()
    if ROOT==cache or ROOT in cache.parents:
        raise ValueError("raw cache must be outside research workspace")
    cache.mkdir(parents=True,exist_ok=True)
    out=run(cache,a.collect)
    with a.output.open("x") as f:
        json.dump(out,f,sort_keys=True,indent=2)
        f.write("\n")
    print(out["status"],"paired=",out["paired"])


if __name__=="__main__":
    main()
