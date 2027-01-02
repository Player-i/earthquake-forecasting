"""Metadata-only maturity/readiness gate for the V5.43 panel."""
from __future__ import annotations

MATURITY_MS = 1_799_553_600_000  # 2027-01-10 04:00:00 UTC
REQUIRED_EVIDENCE = frozenset({
    "original_forecast_pair",
    "independent_receipt_chain",
    "technical_catalog_receipt",
    "issuance_clocks",
    "forty_eight_hour_age",
    "overlap_clearance",
    "response_hashes",
})

def evaluate_readiness(now_ms: int, evidence_keys=()):
    """Return readiness metadata; this function never authorizes a score."""
    if type(now_ms) is not int or now_ms < 0:
        raise ValueError("invalid current clock")
    supplied = set(evidence_keys)
    if not supplied.issubset(REQUIRED_EVIDENCE):
        raise ValueError("unknown evidence key")
    missing = sorted(REQUIRED_EVIDENCE - supplied)
    if now_ms < MATURITY_MS:
        status = "not_mature"
    elif missing:
        status = "mature_but_missing_evidence"
    else:
        status = "mature_metadata_only_requires_independent_authentication"
    return {
        "panel": "V5.43",
        "maturity_ms": MATURITY_MS,
        "status": status,
        "missing_evidence": missing,
        "score_authorized": False,
        "payload_values_accessed": False,
    }
