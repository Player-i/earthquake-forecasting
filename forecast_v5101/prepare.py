"""Replay native V5.97 geometry and explicitly classified preferred calibration."""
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


from forecast_v5101.calibration import calibration_count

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
    n,by_year,coverage,diagnostic=calibration_count(cache/ROLLINS_NAME,native)
    fingerprint={"geometry_convention":"source_author_PPE_native_exact_common_active",
                 "V597_geometry_ledger_sha256":GEOMETRY_LEDGER_SHA256,
                 "spatial_cells":len(native),"active_space_magnitude_bins":len(p),
                 "terminal_upper_edge":str(pt),"terminal_semantic":"M>=8.95",
                 "native_mask_sha256":COMMON_NATIVE_MASK_SHA256,"canonical_mask_sha256":CANONICAL_MASK_SHA256,
                 "native_active_vs_canonical":CANONICAL_DISCREPANCY,
                 "PPE_rate_fingerprint_sha256":native_fingerprint(p),"SUP_rate_fingerprint_sha256":native_fingerprint(q),
                 "calibration_source_commit":ROLLINS_COMMIT,"calibration_source_sha256":SPECS[ROLLINS_NAME][2],
                 "calibration_count":n,"calibration_eligible_counts_by_year":by_year,
                 "calibration_all_confirmed_earthquakes_by_year":coverage,
                 "unknown_type_diagnostic":diagnostic,
                 "calibration_start":CAL_START.isoformat(),"calibration_end_exclusive":CAL_END.isoformat(),
                 "calibration_days":(CAL_END-CAL_START).days}
    return p,q,n,fingerprint
