"""Independent offline V5.73 audit: DOM XML + chord distance, locked old labels,
probabilities and separate exact paired resampling. No requests, raw outputs,
or per-event source attribution. Run as `python -m forecast_v573.verify ...`.
"""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime as DT, timezone
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from xml.dom import minidom as XD
import csv
import json
import math

from forecast_v564.audit import outcomes, release
from forecast_v569.stress import PINS, TARGETS

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def children(node, name):
    return [x for x in node.childNodes if x.nodeType == x.ELEMENT_NODE and x.localName == name]


def path(node, *names):
    for name in names:
        matches = children(node, name)
        if len(matches) != 1:
            return ""
        node = matches[0]
    return "".join(x.data for x in node.childNodes if x.nodeType == x.TEXT_NODE).strip()


def timestamp(time):
    t = DT.fromisoformat(time.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp() * 1000


def vector(lat, lon):
    lat, lon = map(math.radians, [lat, lon])
    return [math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)]


def count_classes(raw, g, t0, t1):
    result = dict(n_events=0, preferred_class=0, all_class=0, other_class=0)
    if not raw:
        return result, Counter()
    dom = XD.parseString(raw)
    assert dom.documentElement.localName == "quakeml"
    ep, = children(dom.documentElement, "eventParameters")
    events = children(ep, "event")
    result["n_events"] = len(events)
    center = vector(*g[:2])
    chordlimit = 2 * math.sin(math.radians(g[2]/111.12)/2)
    metadata = Counter()
    for event in events:
        if path(event, "type").lower() not in ("", "unknown", "not reported", "earthquake"):
            continue
        origins = {x.getAttribute("publicID"): x for x in children(event, "origin")}
        pref_oi = path(event, "preferredOriginID")
        pref_mi = path(event, "preferredMagnitudeID")
        for mag in children(event, "magnitude"):
            oi = path(mag, "originID")
            origin = origins.get(oi)
            if origin is None:
                continue
            try:
                v = float(path(mag, "mag", "value"))
                t = timestamp(path(origin, "time", "value"))
                lat = float(path(origin, "latitude", "value"))
                lon = float(path(origin, "longitude", "value"))
                dep = float(path(origin, "depth", "value")) / 1000
            except ValueError:
                continue
            if not all(math.isfinite(k) for k in [v, t, lat, lon, dep]):
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            if not (t0 <= t < t1 and g[3] <= dep <= g[4] and
                    math.dist(center, vector(lat, lon)) <= chordlimit):
                continue
            label = 2 if v >= 3.95 else 1 if v >= 2.95 else 0
            if oi == pref_oi and mag.getAttribute("publicID") == pref_mi:
                result["preferred_class"] = max(label, result["preferred_class"])
                if label:
                    # Report only aggregate provenance-field presence. Do not
                    # substitute author for agency in the frozen comparison.
                    oa = path(origin, "creationInfo", "agencyID")
                    ma = path(mag, "creationInfo", "agencyID")
                    au = path(mag, "creationInfo", "author")
                    metadata[(bool(oa), bool(ma), bool(oa and oa.upper() == au.upper()))] += 1
            ma = path(mag, "creationInfo", "agencyID").upper()
            oa = path(origin, "creationInfo", "agencyID").upper()
            if ma and ma == oa:
                result["all_class"] = max(label, result["all_class"])
                if ma not in ("NEIC", "US", "USGS", "ISC"):
                    result["other_class"] = max(label, result["other_class"])
    return result, metadata


def logmass(pair, label):
    a, b = map(float, pair)
    assert 0 <= b <= a <= 1
    mass = [max(x, 1e-6) for x in (1-a, a-b, b)]
    return math.log(mass[label]) - math.log(math.fsum(mass))


def exact_interval(diff):
    """Quantile of ordered resamples computed via integer multiplicities."""
    n = len(diff)
    weighted = []
    for ids in combinations_with_replacement(range(n), n):
        w = math.factorial(n)
        for m in Counter(ids).values():
            w //= math.factorial(m)
        weighted.append((math.fsum(diff[i] for i in ids)/n, w))
    weighted.sort()
    assert sum(w for _, w in weighted) == n**n
    q = []
    for numerator in (1, 39):
        cumulative = 0
        for value, weight in weighted:
            cumulative += weight
            if 40*cumulative >= numerator*n**n:
                q.append(math.exp(value))
                break
    return q


def verify(data, work63, work64, cache, results):
    access = {r["vid"]: r for r in rows(results/"access.csv")}
    previous = rows(ROOT/"results/v5.72/access.csv")
    assert len(access) == len(previous) == 14 and set(access) == {x["vid"] for x in previous}
    assert sum(x["status"] == "ok" for x in previous) == 13
    for x in previous:
        if x["status"] == "ok":
            assert access[x["vid"]] == x
        else:
            assert x["http_status"] == "429" and x["url"] == access[x["vid"]]["url"]
    classes = {r["vid"]: r for r in rows(results/"classes.csv")}
    recovery = {r["vid"]: r for r in rows(results/"recovery.csv")}
    summary = rows(results/"summary.csv")
    assert set(classes) == set(access)
    checked, provenance = 0, Counter()
    for panel, work in ((63, work63), (64, work64)):
        prior_root = ROOT/f"results/v5.{panel}"
        manifest = prior_root/"manifest.csv"
        assert sha256(manifest.read_bytes()).hexdigest() == PINS[panel]
        if panel == 64:
            assert sha256((prior_root/"responses.csv").read_bytes()).hexdigest() == TARGETS
            pins = {r["vid"]: r["content_sha256"] for r in rows(prior_root/"responses.csv")}
        issues = rows(manifest)
        valid = []
        for issue in issues:
            vid, update = issue["vid"], issue["update_time"]
            t0, t1 = map(int, [issue["t0"], issue["t1"]])
            prob, fd = release(issue, work)  # earlier independent, hash-verified quadrature
            p = fd["parameters"]
            b = p["aftershock_search_region"]
            g = (b["center"]["lat"], b["center"]["lon"], b["radius"], p["min_depth"], p["max_depth"])
            a = access[vid]
            assert a["status"] == "ok"
            url = urlsplit(a["url"])
            assert url.scheme == "https" and url.netloc == "www.isc.ac.uk" and url.path == "/fdsnws/event/1/query"
            q = parse_qs(url.query)
            assert timestamp(q["starttime"][0]) == t0 and timestamp(q["endtime"][0]) == t1
            assert float(q["latitude"][0]) == round(g[0], 6) and float(q["longitude"][0]) == round(g[1], 6)
            assert math.isclose(float(q["maxradius"][0]), round(1.02*g[2]+2, 3)/111.12)
            assert q["includeallorigins"] == q["includeallmagnitudes"] == ["true"]
            assert q["format"] == ["xml"] and q["nodata"] == ["204"]
            assert not set(q) & {"mindepth", "maxdepth", "minmagnitude"}
            raw = (cache/f"{update}.xml").read_bytes()
            assert sha256(raw).hexdigest() == a["response_sha256"] and len(raw) == int(a["n_bytes"])
            assert a["http_status"] == ("200" if raw else "204")
            counts, meta = count_classes(raw, g, t0, t1)
            provenance.update(meta)
            c = classes[vid]
            assert all(int(c[k]) == v for k, v in counts.items())
            checked += 1
            try:
                old, = outcomes(panel, work, prior_root, [issue], [(prob, fd)], data)
            except (AssertionError, OSError, ValueError):
                assert panel == 64 and c["original_class"] == ""
                assert recovery[vid]["status"] == "unavailable" and recovery[vid]["locked_digest"] == pins[vid]
                continue
            assert int(float(c["original_class"])) == old
            if panel == 64:
                assert recovery[vid]["status"] == "hash_match" and recovery[vid]["locked_digest"] == recovery[vid]["recovered_digest"] == pins[vid]
            valid.append((prob, old, counts))
        ss = [r for r in summary if int(r["panel"]) == panel]
        assert len(ss) == 27 and len(valid) > 0
        for line in ss:
            source, candidate, reference = (line[k] for k in ("source", "candidate", "reference"))
            d0, d1 = [], []
            old_labels, positive_labels = [], []
            for prob, old, counts in valid:
                positive = counts[source]
                amended = max(old, positive)
                d0.append(logmass(prob[candidate], old)-logmass(prob[reference], old))
                d1.append(logmass(prob[candidate], amended)-logmass(prob[reference], amended))
                old_labels.append(old)
                positive_labels.append(positive)
            d = {"original": d0, "positive_union": d1,
                 "union_over_original": [y-x for x,y in zip(d0,d1)]}[line["comparison"]]
            want = math.exp(math.fsum(d)/len(d))
            lo, hi = exact_interval(d)
            assert int(line["n"]) == len(d)
            assert int(line["prior_m3"]) == sum(x>0 for x in old_labels)
            assert int(line["prior_m4"]) == sum(x==2 for x in old_labels)
            assert int(line["positive_m3"]) == sum(x>0 for x in positive_labels)
            assert int(line["positive_m4"]) == sum(x==2 for x in positive_labels)
            assert int(line["upward"]) == sum(y>x for x,y in zip(old_labels,positive_labels))
            assert line["coverage"] == ("full" if len(valid)==len(issues) else "hash_matched_subset")
            assert all(math.isclose(float(line[k]), v, rel_tol=1e-10, abs_tol=1e-12) for k, v in [("ratio", want),("low", lo),("high", hi)])
        print(f"Panel V5.{panel}: {len(valid)}/{len(issues)} hash-matched original labels; 27 independent score/interval rows agree")
    assert checked == 14 and len(summary) == 54
    print("All 14 exact query geometries, timestamps, response hashes and classes reproduced; 13 earlier successes identical")
    print("Aggregate preferred positive provenance (origin agency present, magnitude agency present, magnitude author agrees with origin agency):", dict(provenance))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data", "work63", "work64", "cache", "results"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify(args.data, args.work63, args.work64, args.cache, args.results)
