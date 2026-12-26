"""Independent offline check for the V5.77 positive attribution, never requests data.

Usage: python -m forecast_v577.verify /external/cache results/v5.77/audit.json
Only flags, counts and payload fingerprints are printed, never event values.
"""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal as D
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from xml.dom import minidom

ROOT = Path(__file__).resolve().parents[1]
VID = "us7000tgb6/1790689098552"
PINS = {
    "results/v5.73/access.csv": "84c61371b1489d9a95b34bb6e0615505329a32f7dc41765f98d5da5537049952",
    "results/v5.73/classes.csv": "d1d903d3a0b72578ccd121ec05b3db95439a5cef6a7efe410d1e0598ce7b65dd",
    "results/v5.64/manifest.csv": "03fdd66ef898a0cee72140deec989043b2493fee784a0bb0a9beb517f4cd3ece",
}
PIN_ISF = "935a8768afe376e191c85e3ce1c0c0720be492eb92fe2dad9cdac3cd24d6edf3"
PIN_XML = "dfa4f4b5f0d6979f5f91059c23712ea4a3d75626e5093fe472a922dd4acf5b1f"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def check(condition):
    if not condition:
        raise ValueError("independent aggregate verification failed")


def load_row(name):
    p = ROOT / name
    check(sha256(p.read_bytes()).hexdigest() == PINS[name])
    with p.open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["vid"] == VID]
    check(len(rows) == 1)
    return rows[0]


def utc_ms(dt):
    check(dt.tzinfo == timezone.utc)
    delta = dt - EPOCH
    return D(delta.days * 86400000 + delta.seconds * 1000) + D(delta.microseconds) / 1000


def sphere_dist(lat, lon, clat, clon):
    def vector(y, x):
        y, x = map(math.radians, (float(y), float(x)))
        return [math.cos(y) * math.cos(x), math.cos(y) * math.sin(x), math.sin(y)]
    a, b = vector(lat, lon), vector(clat, clon)
    chord = math.sqrt(math.fsum((i-j)**2 for i, j in zip(a, b)))
    return math.degrees(2*math.asin(min(1, chord/2))) * 111.12


def inside(row, t0, t1, g, rounding):
    lat, lon, rad, depmin, depmax = g
    t, y, x, z, _ = row
    dt, dyx, dz = (D(5), .0001*111.12, D(".05")) if rounding else (D(0), 0, D(0))
    return (t0 <= t-dt and t+dt < t1 and depmin <= z-dz and z+dz <= depmax
            and sphere_dist(y, x, lat, lon) + dyx <= rad)


def isf(raw):
    # Parse only fixed-column records inside the standardized ISF body.
    lines = raw.decode("ascii").splitlines()
    check(lines[:2] == ["DATA_TYPE EVENT ISF2.1", "ISC Bulletin"] and lines.count("STOP") == 1)
    lines = lines[2:lines.index("STOP")]
    e = [s for s in lines if s.startswith("Event ")]
    o = [s for s in lines if re.match(r"^\d{4}/\d{2}/\d{2} ", s)]
    m = [s for s in lines if len(s) == 41 and not s.startswith("Event ") and s.strip()]
    check(len(e) == len(o) == 1 and len(m) == 3)
    e, o = e[0], o[0]
    event = int(e[6:17])
    origin = int(o[128:139])
    check(o[118:127].strip().upper() == "IDC")
    check(o[115:117].strip().lower() in {"ke","se","fe","de","uk","u",""})
    check(all(int(x[30:41]) == origin for x in m))
    matches = [x for x in m if x[:5].strip().lower() == "mb"
               and not x[5].strip() and x[20:29].strip().upper() == "IDC"]
    check(len(matches) == 1)
    mag = D(matches[0][6:10])
    check(mag - D(".05") >= D("3.95"))
    dt = datetime.strptime(o[:22], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return (event, origin), (utc_ms(dt), D(o[36:44]), D(o[45:54]), D(o[71:76]), mag)


def elems(node, name):
    return [x for x in node.childNodes if x.nodeType == x.ELEMENT_NODE and x.localName == name]


def one(node, name):
    children = elems(node, name)
    check(len(children) == 1)
    return children[0]


def value(node, *names):
    for name in names:
        node = one(node, name)
    return "".join(x.data for x in node.childNodes if x.nodeType == x.TEXT_NODE).strip()


def x_id(x):
    # The frozen audit requires numeric IDs in both formats.
    return int(re.search(r"(?:/|=)([0-9]+)$", x).group(1))


def quakeml(raw):
    doc = minidom.parseString(raw)
    check(doc.documentElement.localName == "quakeml")
    evs = elems(one(doc.documentElement, "eventParameters"), "event")
    check(len(evs) == 1)
    ev = evs[0]
    typ = elems(ev, "type")
    check(len(typ) <= 1 and (not typ or value(ev, "type").lower() in
          {"earthquake", "", "unknown", "not reported"}))
    oid, mid = value(ev, "preferredOriginID"), value(ev, "preferredMagnitudeID")
    origins = elems(ev, "origin")
    mags = elems(ev, "magnitude")
    check(len(origins) == 1 and len(mags) == 3)
    check(len({x.getAttribute("publicID") for x in mags}) == 3)
    check(all(value(x, "originID") == oid for x in mags))
    chosen = [x for x in mags if x.getAttribute("publicID") == mid]
    check(len(chosen) == 1)
    o, m = origins[0], chosen[0]
    check(o.getAttribute("publicID") == oid)
    check(value(o, "creationInfo", "agencyID").upper() == "IDC")
    check(value(m, "creationInfo", "author").upper() == "IDC")
    check(value(m, "type").lower() == "mb")
    agency = elems(one(m, "creationInfo"), "agencyID")
    check(not agency or not value(m, "creationInfo", "agencyID"))
    dt = datetime.fromisoformat(value(o, "time", "value").replace("Z", "+00:00"))
    mag = D(value(m, "mag", "value"))
    check(mag >= D("3.95"))
    return (x_id(ev.getAttribute("publicID")), x_id(oid)), (
        utc_ms(dt), D(value(o, "latitude", "value")), D(value(o, "longitude", "value")),
        D(value(o, "depth", "value"))/1000, mag)


def verify(cache, audit_path):
    a = load_row("results/v5.73/access.csv")
    c = load_row("results/v5.73/classes.csv")
    m = load_row("results/v5.64/manifest.csv")
    # Historical outcome classes and eligibility are never changed.
    check(a["http_status"] == "200" and a["status"] == "ok")
    check(float(c["original_class"]) == 0 and c["preferred_class"] == "2")
    g = tuple(D(m[k]) for k in ("reg_lat", "reg_lon", "reg_radius", "min_depth", "max_depth"))
    g = (g[0], g[1], float(g[2]), g[3], g[4])
    t0, t1 = int(m["t0"]), int(m["t1"])
    out = json.loads(audit_path.read_text())
    check(out["status"] == "paired fresh vintage" and out["isf_cache_authenticated"]
          and out["service_framing_removed"] and out["paired"] and not out["prior_xml_bytes_recovered"])
    check(out["prior_xml_sha256"] == a["response_sha256"] != PIN_XML)
    check(all(out[k] == 1 for k in ("isf_events","xml_events","isf_qualifying_pairs","xml_qualifying_pairs")))
    check(out["matching_rule"] == "event-and-origin-ID+precision")
    blobs = {}
    for k, pin, url in (("isf2", PIN_ISF, a["url"].replace("format=xml", "format=isf2")),
                        ("xml", PIN_XML, a["url"])):
        blobs[k] = (cache/(k+".raw")).read_bytes()
        meta = json.loads((cache/(k+".json")).read_text())
        check(meta == out["requests"][k] and meta["response_sha256"] == pin
              and sha256(blobs[k]).hexdigest() == pin and meta["n_bytes"] == len(blobs[k])
              and meta["http_status"] == 200 and meta["url"] == url)
    pair_i, data_i = isf(blobs["isf2"])
    pair_x, data_x = quakeml(blobs["xml"])
    check(pair_i == pair_x)
    check(inside(data_i, t0, t1, g, True) and inside(data_x, t0, t1, g, False))
    check(all(abs(i-j) <= limit for i,j,limit in zip(
        data_i, data_x, (D(5), D(".00005"), D(".00005"), D(".05"), D(".05")))))
    print("Verified: pinned historical ledger, both payload hashes/URLs, unique IDC mb-linked report, "
          "exact event and origin IDs, precision and original-cell membership.")
    print("Fresh XML differs from original fingerprint; no substitution, agency-ID promotion, "
          "independent truth, or forecast score.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("audit", type=Path)
    args = p.parse_args()
    verify(args.cache, args.audit)
