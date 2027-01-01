"""Fail-closed metadata gate for the not-yet-eligible V5.43 successor panel."""
from __future__ import annotations
from dataclasses import dataclass
import re

LEAD_MS = 300_000
SHA_RE = re.compile(r"^[0-9a-f]{64}$")

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(v):
    return isinstance(v, str) and SHA_RE.fullmatch(v) is not None

def clock(v):
    return type(v) is int and v >= 0

@dataclass(frozen=True)
class Candidate:
    source: str
    product_type: str
    code: str
    status: str
    update_ms: int
    index_ms: int
    public_receipt_ms: int
    forecast_sha256: str
    forecast_data_sha256: str
    original_start_ms: int
    original_end_ms: int
    catalog_cutoff_ms: int
    source_metadata_sha256: str
    aliases_sha256: str
    geometry_sha256: str
    cells_sha256: str
    receipt_evidence_sha256: str
    receipt_evidence_kind: str
    receipt_evidence_source: str

    def __post_init__(self):
        need(self.source == "us" and self.product_type == "oaf", "wrong native product")
        need(self.status == "UPDATE" and bool(self.code.strip()), "only UPDATE product")
        vals = (self.update_ms, self.index_ms, self.public_receipt_ms,
                self.original_start_ms, self.original_end_ms, self.catalog_cutoff_ms)
        need(all(clock(v) for v in vals), "invalid clock")
        need(self.original_start_ms < self.original_end_ms, "invalid window")
        need(self.index_ms >= self.update_ms, "index precedes update")
        need(self.index_ms <= self.original_start_ms - LEAD_MS, "insufficient index lead")
        need(self.public_receipt_ms <= self.original_start_ms - LEAD_MS,
             "insufficient public lead")
        need(self.update_ms <= self.public_receipt_ms <= self.index_ms,
             "receipt chronology")
        # The catalog snapshot must be frozen no later than issuance.  Checking
        # only against original_start_ms would allow post-issuance information.
        need(self.catalog_cutoff_ms <= self.index_ms, "future catalog cutoff")
        need(bool(self.receipt_evidence_kind.strip()) and
             bool(self.receipt_evidence_source.strip()), "missing receipt evidence identity")
        need(all(sha(v) for v in (
            self.forecast_sha256, self.forecast_data_sha256,
            self.source_metadata_sha256, self.aliases_sha256,
            self.geometry_sha256, self.cells_sha256,
            self.receipt_evidence_sha256)), "missing hashes")

FIELDS = {
    "source", "product_type", "code", "status", "update_ms", "index_ms",
    "public_receipt_ms", "forecast_sha256", "forecast_data_sha256",
    "original_start_ms", "original_end_ms", "catalog_cutoff_ms",
    "source_metadata_sha256", "aliases_sha256", "geometry_sha256", "cells_sha256",
    "receipt_evidence_sha256", "receipt_evidence_kind", "receipt_evidence_source",
}

def validate_manifest(rows, *, assessment_start_ms, assessment_end_ms,
                      expected_prior_aliases_sha256, expected_geometry_sha256,
                      expected_cells_sha256):
    """Validate sanitized metadata; no payload or target values are accepted."""
    need(clock(assessment_start_ms) and clock(assessment_end_ms)
         and assessment_start_ms < assessment_end_ms, "invalid assessment horizon")
    need(all(sha(v) for v in (expected_prior_aliases_sha256,
                              expected_geometry_sha256, expected_cells_sha256)),
         "missing expected reservations")
    need(isinstance(rows, list) and rows, "empty manifest")
    seen = set()
    accepted = []
    rejected = {"duplicate": 0, "window": 0, "provenance": 0, "malformed": 0}
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS:
            rejected["malformed"] += 1
            continue
        try:
            c = Candidate(**row)
            key = (c.source, c.product_type, c.code, c.update_ms)
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            if not (assessment_start_ms <= c.original_start_ms < c.original_end_ms
                    <= assessment_end_ms):
                rejected["window"] += 1
                continue
            if not (c.aliases_sha256 == expected_prior_aliases_sha256 and
                    c.geometry_sha256 == expected_geometry_sha256 and
                    c.cells_sha256 == expected_cells_sha256):
                rejected["provenance"] += 1
                continue
            accepted.append(c)
        except (ValueError, TypeError, KeyError):
            rejected["malformed"] += 1
    return {
        "status": "necessary_metadata_candidates_only",
        "accepted_count": len(accepted),
        "rejected": rejected,
        "physical_overlap_cleared": False,
        "public_receipt_authenticated": False,
        "payload_values_accessed": False,
        "assessment_score": None,
    }
