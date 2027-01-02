"""Metadata-only OAF provenance and conservative prior-ledger floor.

No network, forecast contents, event labels or score. The structural gate checks
externally established claims; it cannot authenticate the evidentiary receipts.
The prior inventory is deliberately a lower bound, never a V5.111 input lock.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from forecast_v5111.screen import (
    DAY_MS, LEAD_MS, TARGET_START, TARGET_END_EXCL, integer, ident, sha,
)

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"manifest.csv", "screen.csv", "screen_audit.csv", "aliases.csv", "modern.csv"}
ALIAS_COLUMNS = {"mainshock_aliases", "all_ids", "ms_ids", "ms_id", "aliases"}
SOURCES = (
    ("forecast_v561/cohort.py", "PRIOR_PINS"),
    ("forecast_v565/screen.py", "NEW_PINS"),
    ("forecast_v568/cohort.py", "PINS"),
)
EXTRA_PINS = {
    "results/v5.43/aliases.csv":
        "e5d3fe6fe2ff16a42ccc74d58461bf02627fb3ce70a156ad0301c4d77b0d33ad",
}


def _parse_literal_map(path: Path, name: str) -> dict:
    tree = ast.parse(path.read_text())
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in statement.targets
        ):
            d = ast.literal_eval(statement.value)
            if not isinstance(d, dict) or not all(
                isinstance(k, str) and sha(v) for k, v in d.items()
            ):
                raise ValueError("invalid_existing_pin_map")
            return d
    raise ValueError("missing_existing_pin_map")


def previous_pins(root: Path) -> dict:
    """Use only older explicit, source-code-embedded pins; no new trust implied."""
    pins = dict(EXTRA_PINS)
    for file, name in SOURCES:
        entries = _parse_literal_map(root / file, name)
        for key, digest in entries.items():
            key = key if key.startswith("results/") else f"results/{key}"
            if key in pins and pins[key] != digest:
                raise ValueError("prior_pin_conflict")
            pins[key] = digest
    return pins


def alias_values(row: dict) -> set[str]:
    ans = set()
    for field in ALIAS_COLUMNS:
        value = row.get(field)
        if not value:
            continue
        if field == "ms_id":
            values = [value]
        elif field == "aliases":  # V5.43's separate alias ledger
            values = value.split("|")
        else:
            values = json.loads(value)
        if type(values) is not list or not all(ident(v) for v in values):
            raise ValueError("malformed_prior_alias_column")
        ans.update(values)
    return ans


def inventory_floor(root: Path = ROOT) -> dict:
    """Inspect only historical manifest/screen alias fields, emit aggregates.

    Unpinned files are counted separately as a diagnostic; neither group is
    proof of complete historical reservations. No identifiers leave memory.
    """
    pins = previous_pins(root)
    discovered = {}
    for path in (root / "results").glob("v5.*/*.csv"):
        m = re.fullmatch(r"v5\.(\d+)", path.parent.name)
        if m and 23 <= int(m[1]) <= 70 and path.name in NAMES:
            discovered[path.relative_to(root).as_posix()] = path
    codes = set()
    events = set()
    pinned_codes = set()
    rows_total = 0
    total = {"matched_prior_pins": 0, "local_unpinned_files": 0,
             "missing_pinned_files": len(set(pins) - set(discovered)),
             "pin_mismatches": 0, "hash_only_files": 0}
    file_counts = []
    for name, path in sorted(discovered.items()):
        if path.is_symlink():
            raise ValueError("unexpected_prior_symlink")
        digest = sha256(path.read_bytes()).hexdigest()
        prior_pin = pins.get(name)
        if prior_pin is not None and prior_pin != digest:
            total["pin_mismatches"] += 1
            continue
        pinned = prior_pin is not None
        total["matched_prior_pins" if pinned else "local_unpinned_files"] += 1
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if not (fields & (ALIAS_COLUMNS | {"event"})):
                total["hash_only_files"] += 1
            n = 0
            distinct = set()
            for row in reader:
                n += 1
                event = row.get("event")
                values = alias_values(row)
                if event:
                    if not ident(event):
                        raise ValueError("malformed_prior_canonical_identifier")
                    events.add(event)
                    values.add(event)
                distinct.update(values)
            codes.update(distinct)
            if pinned:
                pinned_codes.update(distinct)
            rows_total += n
        file_counts.append({"path": name, "same_as_prior_pin": pinned,
                            "sha256": digest, "rows": n,
                            "distinct_identifiers": len(distinct)})
    return {
        "status": "partial_prior_reservation_floor_only",
        "counts": total,
        "rows": rows_total,
        "distinct_event_columns": len(events),
        "distinct_local_event_or_alias_identifiers": len(codes),
        "distinct_pinned_event_or_alias_identifiers": len(pinned_codes),
        "alias_union_not_event_count": True,
        "physical_overlap_clearance": False,
        "prior_reservations_complete": False,
        "v525_directory_present": (root / "results/v5.25").is_dir(),
        "files": file_counts,
        "target_values_read": False,
        "forecast_values_read": False,
        "assessment_score": None,
    }


@dataclass(frozen=True)
class Version:
    """Historical product identity; public_receipt_ms may be unknown."""
    source: str
    product_type: str
    code: str
    status: str
    update_ms: int
    index_ms: int | None
    public_receipt_ms: int | None
    publication_receipt_sha256: str | None


@dataclass(frozen=True)
class ReleaseFacts:
    """Externally attested, exact original fields—never inferred from current origin."""
    aliases: tuple[str, ...]
    release: Version
    original_origin_ms: int
    catalog_end_ms: int
    creation_ms: int
    start_ms: int
    end_ms: int
    forecast_sha256: str
    technical_sha256: str
    decode_binding_sha256: str


def _same_product(a: Version, b: Version) -> bool:
    return (a.source, a.product_type, a.code) == (b.source, b.product_type, b.code)


def _valid_version(v: Version) -> bool:
    return (
        isinstance(v, Version)
        and ident(v.source) and v.product_type == "oaf" and ident(v.code)
        and v.status in ("UPDATE", "DELETE") and integer(v.update_ms)
        and (v.index_ms is None or integer(v.index_ms))
        and (v.public_receipt_ms is None or integer(v.public_receipt_ms))
        and (v.publication_receipt_sha256 is None or sha(v.publication_receipt_sha256))
        and ((v.public_receipt_ms is None) == (v.publication_receipt_sha256 is None))
    )


def _observed_by(v: Version, cutoff: int) -> str:
    """Three-state deadline proof; missing archival evidence is not 'late'."""
    if not _valid_version(v):
        return "invalid_version"
    # Reject contradictory clocks before classifying an update as late.
    # Otherwise an impossible future producer timestamp could conceal a
    # purported pre-deadline supersession or DELETE.
    if v.index_ms is not None and v.index_ms < v.update_ms:
        return "impossible_index"
    if v.public_receipt_ms is not None and v.public_receipt_ms < v.update_ms:
        return "impossible_receipt"
    if v.update_ms > cutoff:
        return "after_cutoff"
    if v.index_ms is None:
        return "ambiguous"
    if v.index_ms > cutoff:
        # An independently observed earlier public receipt contradicts this
        # conservative indexed-channel rule. Do not select arbitrarily.
        if v.public_receipt_ms is not None and v.public_receipt_ms <= cutoff:
            return "ambiguous"
        return "after_cutoff"
    if v.public_receipt_ms is None or v.public_receipt_ms > cutoff:
        return "ambiguous"
    return "by_cutoff"


def check_release(
    facts: ReleaseFacts,
    history: tuple[Version, ...],
    prior_aliases: frozenset[str],
    *,
    prior_provenance_complete: bool,
    history_provenance_complete: bool,
) -> str:
    """Conservative necessary structural screen; no claim of verified issuance.

    Completion flags must be independently authenticated, not generated by this
    helper. A pass still requires original geometry/reporting cells, byte
    authentication and matched causal evaluation. The function returns codes
    only; no identifiers, clocks, file hashes or raw rows leave memory.
    """
    if prior_provenance_complete is not True or not prior_aliases:
        return "missing_complete_prior_provenance"
    if history_provenance_complete is not True:
        return "missing_complete_version_history"
    if not all(ident(a) for a in prior_aliases):
        return "malformed_prior_aliases"
    if (not facts.aliases or not all(ident(a) for a in facts.aliases)
            or len(set(facts.aliases)) != len(facts.aliases)):
        return "malformed_release_aliases"
    if set(facts.aliases) & prior_aliases:
        return "prior_alias_reserved"
    v = facts.release
    if not _valid_version(v) or v.source != "us" or v.status != "UPDATE":
        return "not_production_oaf_update"
    required_times = (facts.original_origin_ms, facts.catalog_end_ms,
                      facts.creation_ms, facts.start_ms, facts.end_ms)
    if not all(integer(t) for t in required_times):
        return "invalid_exact_original_clock"
    if not (TARGET_START <= facts.start_ms < facts.end_ms <= TARGET_END_EXCL
            and facts.end_ms - facts.start_ms == 30 * DAY_MS):
        return "original_window_mismatch"
    if not (facts.original_origin_ms + 60*DAY_MS <= facts.catalog_end_ms
            <= facts.creation_ms <= v.update_ms):
        return "original_history_cutoff_or_chronology"
    if not (facts.creation_ms - facts.original_origin_ms) % DAY_MS == 0:
        return "not_integer_day_creation_age"
    if not all(sha(h) for h in (facts.forecast_sha256, facts.technical_sha256,
                               facts.decode_binding_sha256)):
        return "missing_authenticated_content_binding"
    if facts.forecast_sha256 == facts.technical_sha256:
        return "nonseparate_content_hashes"
    deadline = facts.start_ms - LEAD_MS
    if _observed_by(v, deadline) != "by_cutoff":
        return "unproved_index_and_public_receipt_by_deadline"
    if not history or not all(_valid_version(other) for other in history):
        return "malformed_version_history"
    if history.count(v) != 1:
        return "missing_or_duplicate_release_in_history"
    keys = [(other.source, other.product_type, other.code, other.update_ms)
            for other in history]
    if len(set(keys)) != len(keys):
        return "duplicate_historical_product_identity"
    for other in history:
        if _same_product(v, other) and other.update_ms > v.update_ms:
            state = _observed_by(other, deadline)
            if state == "by_cutoff":
                return "superseded_or_deleted_by_deadline"
            if state != "after_cutoff":
                return "ambiguous_later_version_at_deadline"
    return "necessary_original_clock_structure_pass_only"
