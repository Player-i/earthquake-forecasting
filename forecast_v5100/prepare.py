"""Strict native V5.97 geometry plus pre-assessment GeoNet preferred calibration."""
import csv
from collections import Counter
from datetime import date
from pathlib import Path
from decimal import Decimal as D
from forecast_v596.prepare import (
    CAL_START, CAL_END, TOL, source_bytes, parse_nodes, parse_native,
    native_fingerprint, event_key, mask_from_rates, need, as_decimal,
)
from forecast_v597.diagnose import geometry, summarize, hashset
from forecast_v598.prepare import (
    GEOMETRY_LEDGER, GEOMETRY_LEDGER_SHA256, COMMON_NATIVE_MASK_SHA256,
    CANONICAL_MASK_SHA256, CANONICAL_DISCREPANCY, validate_geometry, digest,
)
from forecast_v5100.acquire import ROLLINS_NAME, ROLLINS_COLUMNS, ROLLINS_COMMIT, SPECS
import json


def integer(s):
    n=as_decimal(s)
    need(n==n.to_integral_value(),"nonintegral calendar component")
    return int(n)


def calibration_count(path,active_cells):
    """Aggregate preferred reports; no mixed moment tensor fields or learned parameters."""
    by_year=Counter(); seen=set(); coverage=Counter()
    with Path(path).open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f)
        need(r.fieldnames is not None and len(r.fieldnames)==len(set(r.fieldnames))
             and set(ROLLINS_COLUMNS)<=set(r.fieldnames),"preferred calibration schema")
        for row in r:
            need(None not in row and all(row[k] is not None for k in ROLLINS_COLUMNS),"short or oversized CSV row")
            typ=row["eventtype"].strip().lower()
            # A non-earthquake type is excluded, but a missing type is not evidence of absence.
            if typ and typ.lower() not in ("nan","unknown","null","none","na") and typ!="earthquake":
                continue
            y=integer(row["year"])
            if not CAL_START.year<=y<CAL_END.year:
                continue
            need(typ=="earthquake","missing/unknown calibration event type")
            d=date(y,integer(row["month"]),integer(row["day"]))
            need(CAL_START<=d<CAL_END,"calibration calendar mismatch")
            h,m,s=integer(row["hour"]),integer(row["min"]),as_decimal(row["sec"])
            need(0<=h<24 and 0<=m<60 and 0<=s<60,"invalid calibration UTC time")
            coverage[y]+=1
            k=event_key(row["lon_GN"],row["lat_GN"],row["depth_GN"],row["mag_GN"],active_cells)
            if k is not None:
                ident=row["id"].strip()
                need(bool(ident) and ident.lower() not in ("nan","null","none","na") and ident not in seen,
                     "empty or duplicate eligible preferred ID")
                seen.add(ident);by_year[y]+=1
    need(set(by_year)==set(coverage)==set(range(CAL_START.year,CAL_END.year)),
         "missing eligible calibration year")
    return sum(by_year.values()),{str(k):v for k,v in sorted(by_year.items())},{str(k):v for k,v in sorted(coverage.items())}


def prepare(cache):
    cache=Path(cache)
    need(cache.is_absolute() and cache==cache.resolve(),"external cache required")
    need(digest(GEOMETRY_LEDGER)==GEOMETRY_LEDGER_SHA256,"V597 geometry ledger mismatch")
    locked=json.loads(GEOMETRY_LEDGER.read_bytes())
    p_raw=source_bytes(cache/"nz5yrppe_c.dat")
    q_raw=source_bytes(cache/"nz5yrsup_c.dat")
    canonical=parse_nodes(source_bytes(cache/"nz.testing.nodes.dat"))
    gp,gq=geometry(p_raw),geometry(q_raw)
    replayed=summarize(canonical,gp,gq)
    validate_geometry(locked,replayed,COMMON_NATIVE_MASK_SHA256,CANONICAL_MASK_SHA256,CANONICAL_DISCREPANCY)
    native=gp["active"]
    need(native==gq["active"] and hashset(native)==COMMON_NATIVE_MASK_SHA256 and len(native)==6344,
         "native active mask changed")
    p,pt=parse_native(p_raw,native)
    q,qt=parse_native(q_raw,native)
    need(p.keys()==q.keys()==gp["active_bins"] and len(p)==260104 and abs(pt-qt)<=TOL
         and abs(pt-D("10.05"))<=TOL,"native rate support changed")
    n,by_year,coverage=calibration_count(cache/ROLLINS_NAME,native)
    fingerprint={"geometry_convention":"source_author_PPE_native_exact_common_active",
                 "V597_geometry_ledger_sha256":GEOMETRY_LEDGER_SHA256,
                 "spatial_cells":len(native),"active_space_magnitude_bins":len(p),
                 "terminal_upper_edge":str(pt),"terminal_semantic":"M>=8.95",
                 "native_mask_sha256":COMMON_NATIVE_MASK_SHA256,"canonical_mask_sha256":CANONICAL_MASK_SHA256,
                 "native_active_vs_canonical":CANONICAL_DISCREPANCY,
                 "PPE_rate_fingerprint_sha256":native_fingerprint(p),"SUP_rate_fingerprint_sha256":native_fingerprint(q),
                 "calibration_source_commit":ROLLINS_COMMIT,"calibration_source_sha256":SPECS[ROLLINS_NAME][2],
                 "calibration_count":n,"calibration_eligible_counts_by_year":by_year,
                 "calibration_all_earthquakes_by_year":coverage,
                 "calibration_start":CAL_START.isoformat(),"calibration_end_exclusive":CAL_END.isoformat(),
                 "calibration_days":(CAL_END-CAL_START).days}
    return p,q,n,fingerprint
