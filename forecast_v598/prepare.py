"""V5.98 source-author native reporting convention, pretarget geometry lock.

Geometry-only V5.97 is replayed against immutable source bytes and a pinned
aggregate ledger before interpreting rates or calibration. No replacement
of earlier failed canonical gate, intersection, extrapolation or epsilon.
"""
import hashlib
import json
from pathlib import Path
from forecast_v596.prepare import (
    CAL_START, CAL_END, TOL, source_bytes, parse_nodes, parse_native,
    calibration_count, native_fingerprint, event_key, mask_from_rates, need,
)
from forecast_v597.diagnose import geometry, summarize, hashset

ROOT=Path(__file__).resolve().parents[1]
SOURCE_LEDGER=ROOT/'results/v5.96/acquisition.json'
GEOMETRY_LEDGER=ROOT/'results/v5.97/geometry.json'
SOURCE_LEDGER_SHA256='cb65f05375a3c7510578bff19de5c58b50f95ccb75f3d95466b825ef4324ffe9'
GEOMETRY_LEDGER_SHA256='263cf5a5502b3d6a485b6412081d9270a804f6d0d4c66cc3823329f2b4dcbabf'
COMMON_NATIVE_MASK_SHA256='7a5e502650e0e761db6c93238ab9e514471d4db0df6a2910f7e8c41f49e423f2'
CANONICAL_MASK_SHA256='8b719ff43f08476d8ac6b693bd01887669a8252d3a2e7f39e6c263f7c379d779'
CANONICAL_DISCREPANCY={'first': 6344, 'second': 6343, 'common': 6343, 'first_only': 1, 'second_only': 0, 'equal': False}

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def validate_geometry(locked,replayed,native_mask_hash,canonical_hash,discrepancy):
    need(locked.get('status')=='geometry_diagnostic_complete' and locked.get('geometry_only') is True
         and locked.get('rate_values_interpreted') is False and locked.get('calibration_payload_read') is False
         and locked.get('target_payload_read') is False and locked.get('assessment_score') is None,
         'V597 geometry-only provenance')
    need(all(locked[k]==v for k,v in replayed.items()),'V597 geometry replay differs')
    x=replayed['PPE_SUP']
    need(all(x[k]['equal'] is True for k in ('all','active','all_bins','active_bins'))
         and x['terminal_edges_match'] is True,'native grids/masks not exactly equal')
    p,q=replayed['PPE'],replayed['SUP']
    need(p['active_cells']>0 and p['active_cell_sha256']==q['active_cell_sha256']==native_mask_hash,
         'native active mask differs from frozen repair geometry')
    need(replayed['canonical']['mask_sha256']==canonical_hash
         and p['native_active_vs_canonical']==q['native_active_vs_canonical']==discrepancy
         and discrepancy['equal'] is False,'frozen canonical discrepancy differs')

def prepare(cache):
    cache=Path(cache)
    need(cache.is_absolute() and cache==cache.resolve(),'external cache required')
    need(digest(SOURCE_LEDGER)==SOURCE_LEDGER_SHA256,'source acquisition ledger mismatch')
    need(digest(GEOMETRY_LEDGER)==GEOMETRY_LEDGER_SHA256,'V597 geometry ledger mismatch')
    locked=json.loads(GEOMETRY_LEDGER.read_bytes())
    p_raw=source_bytes(cache/'nz5yrppe_c.dat')
    q_raw=source_bytes(cache/'nz5yrsup_c.dat')
    canonical=parse_nodes(source_bytes(cache/'nz.testing.nodes.dat'))
    gp,gq=geometry(p_raw),geometry(q_raw)
    replayed=summarize(canonical,gp,gq)
    validate_geometry(locked,replayed,COMMON_NATIVE_MASK_SHA256,CANONICAL_MASK_SHA256,CANONICAL_DISCREPANCY)
    native=gp['active']
    need(native==gq['active'] and hashset(native)==COMMON_NATIVE_MASK_SHA256,'native active masks differ')
    # Only after the committed geometry proof succeeds do we interpret rates.
    p,pt=parse_native(p_raw,native)
    q,qt=parse_native(q_raw,native)
    need(p.keys()==q.keys()==gp['active_bins'] and abs(pt-qt)<=TOL,'native rate support changed')
    n=calibration_count(source_bytes(cache/'GeoNet_catalog2021.txt'),native)
    fingerprint={'geometry_convention':'source_author_PPE_native_exact_common_active',
                 'source_ledger_sha256':SOURCE_LEDGER_SHA256,'V597_geometry_ledger_sha256':GEOMETRY_LEDGER_SHA256,
                 'spatial_cells':len(native),'active_space_magnitude_bins':len(p),
                 'terminal_upper_edge':str(pt),'terminal_semantic':'M>=8.95',
                 'native_mask_sha256':COMMON_NATIVE_MASK_SHA256,'canonical_mask_sha256':CANONICAL_MASK_SHA256,
                 'native_active_vs_canonical':CANONICAL_DISCREPANCY,
                 'PPE_rate_fingerprint_sha256':native_fingerprint(p),'SUP_rate_fingerprint_sha256':native_fingerprint(q),
                 'calibration_count':n,'calibration_start':CAL_START.isoformat(),
                 'calibration_end_exclusive':CAL_END.isoformat(),'calibration_days':(CAL_END-CAL_START).days}
    return p,q,n,fingerprint
