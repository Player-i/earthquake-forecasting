"""Cross-catalog positive-only challenge; no independent labels or fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from forecast_v555.cohort import geom
from forecast_v564.audit import bounds, outcomes, release, rows
from forecast_v569.stress import logs, PINS, TARGETS
from forecast_v571.audit import parse

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/v5.71"
API = "https://www.isc.ac.uk/fdsnws/event/1/query"
EMPTY = dict(n_events=0, preferred_class=0, all_class=0, other_class=0,
             unknown_types=0, agency_types=[])

def iso(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")

def load_panel(ver, work):
    root = ROOT / "results" / f"v5.{ver}"
    manifest = root / "manifest.csv"
    if sha256(manifest.read_bytes()).hexdigest() != PINS[ver]:
        raise ValueError("changed issue manifest")
    if ver == 64 and sha256((root / "responses.csv").read_bytes()).hexdigest() != TARGETS:
        raise ValueError("changed prior verification ledger")
    issues = rows(manifest)
    forecasts = [release(r, work) for r in issues]
    for r, (_, fd) in zip(issues, forecasts, strict=True):
        if int(r["t0"]) - fd["mainshock"]["mainshock_time"] <= 9 * 86400000:
            raise ValueError("mainshock identity exclusion not guaranteed")
    return root, issues, forecasts

def request_url(r, geo):
    lat, lon, radius, _, _ = geo
    return API + "?" + urllib.parse.urlencode(
        dict(starttime=iso(int(r["t0"])), endtime=iso(int(r["t1"])),
             latitude=round(lat, 6), longitude=round(lon, 6),
             maxradius=round(1.02 * radius + 2, 3) / 111.12,
             includeallorigins="true", includeallmagnitudes="true",
             format="xml", nodata=204))

def collect(item, cache):
    ver, r, geo = item
    base = dict(panel=ver, vid=r["vid"], url=request_url(r, geo))
    p = cache / (r["update_time"] + ".xml")
    meta = p.with_suffix(".json")
    result = dict(base, status="failed", http_status=0, response_sha256="",
                  retrieved_utc="", n_bytes=0, error="")
    try:
        if meta.exists():
            m = json.loads(meta.read_text())
            raw = p.read_bytes()
            if m["url"] != base["url"] or sha256(raw).hexdigest() != m["response_sha256"]:
                raise ValueError("local response cache changed")
            result.update(m)
        else:
            with urllib.request.urlopen(base["url"], timeout=45) as response:
                raw = response.read(16_000_001)
                result.update(http_status=response.status,
                              response_sha256=sha256(raw).hexdigest(),
                              retrieved_utc=datetime.now(timezone.utc).isoformat(),
                              n_bytes=len(raw))
                p.write_bytes(raw)
                meta.write_text(json.dumps(result))
        if result["http_status"] == 204 and not raw:
            counts = dict(EMPTY)
        elif result["http_status"] == 200 and len(raw) <= 16_000_000:
            counts = parse(raw, geo, int(r["t0"]), int(r["t1"]))
            if counts["n_events"] >= 40000:
                raise ValueError("possible result limit")
        else:
            raise ValueError("non-successful or oversized response")
        result.update(status="ok", error="", **counts)
    except Exception as exc:
        # No raw event strings/errors may be included in committed ledger.
        result.update(status="failed", error=type(exc).__name__)
        if hasattr(exc, "code"):
            result["http_status"] = exc.code
    return result

def compare(pairs, labels, positive):
    labels = np.asarray(labels)
    positive = np.asarray(positive)
    if (labels.shape != positive.shape or labels.ndim != 1 or
        len(labels) == 0 or not np.isin(labels, [0,1,2]).all() or
        not np.isin(positive,[0,1,2]).all()):
        raise ValueError("invalid labels")
    union = np.maximum(labels, positive)
    for candidate, reference in [("nested", "usgs"), ("candidate", "usgs"),
                                 ("candidate", "nested")]:
        d = np.stack([logs(p[candidate]) - logs(p[reference]) for p in pairs])
        original = d[np.arange(len(labels)),labels]
        stressed = d[np.arange(len(labels)),union]
        for comparison, diff in [("original",original), ("positive_union",stressed),
                                 ("union_over_original",stressed-original)]:
            (lo, hi), _ = bounds(diff)
            yield dict(candidate=candidate, reference=reference, comparison=comparison,
                       n=len(labels), prior_m3=int(sum(labels>0)),
                       prior_m4=int(sum(labels==2)), positive_m3=int(sum(positive>0)),
                       positive_m4=int(sum(positive==2)), upward=int(sum(union>labels)),
                       ratio=np.exp(diff.mean()), low=lo, high=hi)

def main():
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work63", "work64", "cache", "output"):
        a.add_argument(name, type=Path)
    o = a.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    panels = {v: load_panel(v,w) for v,w in [(63,o.work63),(64,o.work64)]}
    items = [(v,r,geom(fd)) for v,(_,rs,fs) in panels.items()
             for r,(_,fd) in zip(rs,fs,strict=True)]
    if len(items)!=14:
        raise ValueError("wrong population")
    o.cache.mkdir(parents=True,exist_ok=True)
    o.output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(lambda x: collect(x,o.cache),items))
    keys = ("panel","vid","url","status","http_status","response_sha256",
            "retrieved_utc","n_bytes","error")
    pd.DataFrame([{k:r[k] for k in keys} for r in records]).to_csv(
        o.output/"access.csv",index=False,mode="x")
    if any(r["status"]!="ok" for r in records):
        print("Access or parsing incomplete",sum(r["status"]=="ok" for r in records),"/14; no score")
        return
    ledger = []
    stats = []
    recovery = []
    agency_summary = []
    for ver, work in [(63,o.work63),(64,o.work64)]:
        root, issues, forecasts=panels[ver]
        rs=[r for r in records if r["panel"]==ver]
        if ver == 63:
            old = outcomes(ver,work,root,issues,forecasts,o.data)
        else:
            old = []
            pins={r["vid"]:r["content_sha256"] for r in rows(root/"responses.csv")}
            for issue, f in zip(issues,forecasts,strict=True):
                try:
                    y, = outcomes(ver,work,root,[issue],[f],o.data)
                    old.append(y)
                    recovery.append(dict(vid=issue["vid"],status="hash_match",
                                         locked_digest=pins[issue["vid"]],recovered_digest=pins[issue["vid"]]))
                except (AssertionError, OSError, ValueError):
                    path=work/"targets"/issue["update_time"]/(issue["event"]+".targets")
                    digest=""
                    if path.exists():
                        try:
                            features=json.loads(path.read_bytes())["features"]
                            canonical=sorted([e["id"],e["properties"]["type"],e["properties"]["time"],
                                              e["properties"]["mag"],e["geometry"]["coordinates"]]
                                             for e in features)
                            digest=sha256(json.dumps([issue["vid"],canonical],
                                         separators=(",",":")).encode()).hexdigest()
                        except (KeyError,ValueError,TypeError):
                            pass
                    old.append(None)
                    recovery.append(dict(vid=issue["vid"],status="unavailable",
                                         locked_digest=pins[issue["vid"]],recovered_digest=digest))
        for r,y in zip(rs,old,strict=True):
            ledger.append(dict(panel=ver,vid=r["vid"],original_class=y,
                               **{k:r.get(k,0) for k in ("n_events","preferred_class",
                                    "all_class","other_class","unknown_types","n_unresolved_preferred",
                                    "n_unresolved_magnitude_links","n_invalid_origins","n_invalid_magnitudes",
                                    "n_preferred_linked","n_all_linked","n_other_linked",
                                    "n_preferred_in_cell","n_all_in_cell","n_other_in_cell","n_excluded_events")}))
        # Do not publish individual events or agency/magnitude types linked to cells.
        types=sorted({tuple(a) for r in rs for a in r["agency_types"]})
        agency_summary.extend(dict(panel=ver,agency=ag,magtype=mt) for ag,mt in types)
        valid=[i for i,y in enumerate(old) if y is not None]
        if not valid:
            continue
        for label in ("preferred_class","all_class","other_class"):
            stats.extend(dict(panel=ver, source=label,
                              coverage="full" if len(valid)==len(old) else "hash_matched_subset", **z)
                         for z in compare([forecasts[i][0] for i in valid],
                            [old[i] for i in valid],[rs[i][label] for i in valid]))
    pd.DataFrame(recovery).to_csv(o.output/"recovery.csv",index=False,mode="x")
    pd.DataFrame(agency_summary,columns=["panel","agency","magtype"]).to_csv(
        o.output/"agencies.csv",index=False,mode="x")
    pd.DataFrame(ledger).to_csv(o.output/"classes.csv",index=False,mode="x")
    pd.DataFrame(stats).to_csv(o.output/"summary.csv",index=False,mode="x")
    print(pd.DataFrame(ledger).groupby("panel").sum(numeric_only=True).to_string())

if __name__=="__main__":
    main()
