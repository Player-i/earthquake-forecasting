"""Metadata-only gate for an authentic USGS OAF native endpoint.

This module never retrieves forecast or catalog bytes. It validates a sanitized
external product manifest before a later scoring implementation is allowed to
read any payload. A passing synthetic fixture is not evidence that a historical
release exists or that an assessment is independent.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

LEAD_MS = 300_000
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def sha(x: object) -> bool:
    return isinstance(x, str) and SHA_RE.fullmatch(x) is not None


def clock(x: object) -> bool:
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class Product:
    source: str
    product_type: str
    code: str
    status: str
    update_ms: int
    index_ms: int
    forecast_sha256: str
    forecast_data_sha256: str
    original_start_ms: int
    original_end_ms: int
    catalog_cutoff_ms: int
    source_metadata_sha256: str

    def __post_init__(self) -> None:
        need(self.source == "us" and self.product_type == "oaf", "wrong native product")
        need(bool(self.code.strip()) and self.status == "UPDATE", "only original UPDATE admitted")
        need(all(clock(x) for x in (self.update_ms, self.index_ms, self.original_start_ms,
                                    self.original_end_ms, self.catalog_cutoff_ms)), "invalid clock")
        need(self.original_start_ms < self.original_end_ms, "invalid forecast window")
        need(self.catalog_cutoff_ms <= self.original_start_ms, "future catalog cutoff")
        need(self.index_ms <= self.original_start_ms - LEAD_MS, "insufficient public lead")
        need(self.index_ms >= self.update_ms, "index precedes producer update")
        need(sha(self.forecast_sha256) and sha(self.forecast_data_sha256)
             and sha(self.source_metadata_sha256), "missing content/source hashes")


def validate_manifest(rows: object, *, assessment_start_ms: int,
                      assessment_end_ms: int, prior_aliases_sha256: str,
                      required_source_receipt_sha256: str) -> dict:
    """Validate aggregate sanitized products and reject overlap/ambiguity.

    `rows` must contain no payload, rates, probabilities, locations, magnitudes,
    labels, or target identifiers. Alias and spatial non-overlap attestations
    are external hash-bound evidence and cannot be inferred here.
    """
    need(type(rows) is list and rows, "empty release manifest")
    need(clock(assessment_start_ms) and clock(assessment_end_ms)
         and assessment_start_ms < assessment_end_ms, "invalid assessment horizon")
    need(sha(prior_aliases_sha256) and sha(required_source_receipt_sha256), "missing external locks")
    seen = set()
    accepted = []
    rejected = {"duplicate": 0, "window": 0, "noncausal": 0, "malformed": 0}
    for row in rows:
        if not isinstance(row, dict):
            rejected["malformed"] += 1
            continue
        allowed = {"source","product_type","code","status","update_ms","index_ms",
                   "forecast_sha256","forecast_data_sha256","original_start_ms",
                   "original_end_ms","catalog_cutoff_ms","source_metadata_sha256",
                   "aliases_sha256","geometry_sha256","cells_sha256","receipt_sha256"}
        if set(row) != allowed:
            rejected["malformed"] += 1
            continue
        try:
            p = Product(**{k: row[k] for k in Product.__dataclass_fields__})
            need(sha(row["aliases_sha256"]) and sha(row["geometry_sha256"])
                 and sha(row["cells_sha256"]) and sha(row["receipt_sha256"]), "external locks")
            key = (p.source, p.product_type, p.code, p.update_ms)
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            # Original windows must lie entirely in the new assessment period.
            if not (assessment_start_ms <= p.original_start_ms < p.original_end_ms <= assessment_end_ms):
                rejected["window"] += 1
                continue
            accepted.append(p)
        except (ValueError, TypeError, KeyError):
            rejected["malformed"] += 1
    return {"status": "metadata_only_eligible_candidates",
            "accepted_count": len(accepted), "rejected": rejected,
            "prior_aliases_sha256": prior_aliases_sha256,
            "source_receipt_sha256": required_source_receipt_sha256,
            "physical_overlap_attested": False,
            "original_public_receipt_attested": False,
            "payload_values_accessed": False,
            "assessment_score": None}

