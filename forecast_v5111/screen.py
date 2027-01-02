"""Offline, necessary-only OAF release-clock screen (no network or scoring).

Concrete run requires an independently authorized metadata snapshot, a
separately authorized sanitized prior reservation inventory, and a previously
committed input lock.  This program never makes a lock from unknown bytes.
Only aggregate counters are exported; no event IDs or per-product rows.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from forecast_v596.acquire import external

ROOT = Path(__file__).resolve().parents[1]
COUNT_RECEIPT = ROOT / "results/v5.110/counts.json"
LOCK = ROOT / "results/v5.111/input-lock.json"
COUNT_SHA = "b0d86d52efb75a71d07433eec6f501e031e18e7d11c57e748d9843bf5c5c201a"
EXPECTED_COUNT = 131
DAY_MS = 86_400_000
LEAD_MS = 300_000
MAX_BYTES = 16 * 1024 * 1024
MAX_MS = 253402300799999
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def utc_ms(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()) * 1000


ORIGIN_START = utc_ms("2024-01-01T00:00:00")
ORIGIN_END_EXCL = utc_ms("2024-11-01T00:00:00")
TARGET_START = utc_ms("2024-10-01T00:00:00")
TARGET_END_EXCL = ORIGIN_END_EXCL
LATEST_START = TARGET_END_EXCL - 30 * DAY_MS
EARLIEST_AGE = 60 * DAY_MS

META_KEYS = {"source_count_ledger_sha256", "discovery"}
DISCOVERY_KEYS = {"start_ms", "end_ms", "producttype", "includedeleted",
                  "reported_count", "complete", "events"}
EVENT_KEYS = {"id", "aliases", "origin_ms", "history_complete", "products"}
PRODUCT_KEYS = {"source", "type", "code", "update_ms", "index_ms", "status",
                "forecast_sha256", "forecast_data_sha256"}
RESERVATION_KEYS = {"complete", "aliases", "source_ledger_sha256s"}
LOCK_KEYS = {"metadata_sha256", "prior_reservations_sha256",
             "source_count_ledger_sha256", "metadata_authorized",
             "prior_reservation_provenance_complete"}
UPDATE_EXCLUSIONS = ("source_not_us", "prior_alias_reservation", "age_lt_60d",
                     "index_before_update", "missing_or_nonseparate_hash_pair",
                     "latest_start_lead_lt_300s")


def need(condition, code):
    if not condition:
        raise ValueError(code)


def exact_keys(value, keys, code):
    need(type(value) is dict and set(value) == keys, code)


def integer(value):
    return type(value) is int and 0 <= value <= MAX_MS


def ident(value):
    return type(value) is str and IDENTIFIER.fullmatch(value) is not None


def sha(value):
    return type(value) is str and SHA256.fullmatch(value) is not None


def hash_pair(p):
    a, b = p["forecast_sha256"], p["forecast_data_sha256"]
    return sha(a) and sha(b) and a != b


def unique_aliases(values, code):
    need(type(values) is list and all(ident(v) for v in values), code)
    result = set(values)
    need(len(result) == len(values), code)
    return result


def reservation_set(prior):
    exact_keys(prior, RESERVATION_KEYS, "invalid_prior_reservation_schema")
    need(prior["complete"] is True, "incomplete_prior_reservation_assertion")
    provenance = prior["source_ledger_sha256s"]
    need(type(provenance) is list and bool(provenance)
         and all(sha(v) for v in provenance)
         and len(set(provenance)) == len(provenance),
         "invalid_prior_reservation_provenance")
    aliases = unique_aliases(prior["aliases"], "invalid_prior_alias_inventory")
    need(bool(aliases), "empty_prior_alias_inventory")
    return aliases


def validate_metadata(meta, expected_count):
    """Validate every row *before* counting/excluding any row."""
    exact_keys(meta, META_KEYS, "invalid_metadata_schema")
    need(meta["source_count_ledger_sha256"] == COUNT_SHA, "count_receipt_pin_mismatch")
    d = meta["discovery"]
    exact_keys(d, DISCOVERY_KEYS, "invalid_discovery_schema")
    need(type(d["start_ms"]) is int and d["start_ms"] == ORIGIN_START
         and type(d["end_ms"]) is int and d["end_ms"] == ORIGIN_END_EXCL - 1
         and d["producttype"] == "oaf" and d["includedeleted"] is True
         and d["complete"] is True,
         "invalid_discovery_parameters_or_completeness")
    events = d["events"]
    need(type(expected_count) is int and expected_count >= 0
         and type(d["reported_count"]) is int
         and d["reported_count"] == expected_count
         and type(events) is list and len(events) == expected_count,
         "discovery_count_or_inventory_mismatch")
    seen_aliases, seen_products = set(), set()
    out = []
    for e in events:
        exact_keys(e, EVENT_KEYS, "invalid_event_metadata_schema")
        need(ident(e["id"]), "invalid_event_identifier")
        aliases = unique_aliases(e["aliases"], "invalid_event_aliases") | {e["id"]}
        need(not (aliases & seen_aliases), "duplicate_or_ambiguous_event_alias")
        seen_aliases.update(aliases)
        need(integer(e["origin_ms"]) and ORIGIN_START <= e["origin_ms"] < ORIGIN_END_EXCL,
             "origin_outside_frozen_discovery_bounds")
        need(e["history_complete"] is True and type(e["products"]) is list and bool(e["products"]),
             "incomplete_historical_product_inventory")
        for p in e["products"]:
            exact_keys(p, PRODUCT_KEYS, "invalid_product_metadata_schema")
            need(ident(p["source"]) and p["type"] == "oaf" and ident(p["code"]),
                 "invalid_product_identifier_or_type")
            need(integer(p["update_ms"]) and integer(p["index_ms"]),
                 "invalid_product_clock")
            need(p["status"] in ("UPDATE", "DELETE"), "invalid_product_status")
            need(all(p[k] is None or sha(p[k])
                     for k in ("forecast_sha256", "forecast_data_sha256")),
                 "invalid_published_hash_metadata")
            key = (p["source"], p["type"], p["code"], p["update_ms"])
            need(key not in seen_products, "duplicate_or_ambiguous_product_identity")
            seen_products.add(key)
        out.append((e["origin_ms"], aliases, e["products"]))
    return out


def screen(meta, prior, *, expected_count=EXPECTED_COUNT):
    """Compute only aggregate necessary-clock eligibility counters.

    The expected_count override exists for synthetic tests. The concrete CLI
    always uses EXPECTED_COUNT and locks the exact input/reservation bytes.
    """
    reserved = reservation_set(prior)
    events = validate_metadata(meta, expected_count)
    first = Counter({k: 0 for k in UPDATE_EXCLUSIONS})
    n_updates = n_deletes = n_candidates = 0
    reserved_events = unreserved_with_updates = candidate_events = 0
    for origin, aliases, products in events:
        held = bool(aliases & reserved)
        reserved_events += int(held)
        unreserved_with_updates += int(not held and any(p["status"] == "UPDATE" for p in products))
        potential = False
        for p in products:
            if p["status"] == "DELETE":
                n_deletes += 1
                continue
            n_updates += 1
            u, i = p["update_ms"], p["index_ms"]
            if p["source"] != "us":
                reason = "source_not_us"
            elif held:
                reason = "prior_alias_reservation"
            elif u < origin + EARLIEST_AGE:
                reason = "age_lt_60d"
            elif i < u:
                reason = "index_before_update"
            elif not hash_pair(p):
                reason = "missing_or_nonseparate_hash_pair"
            elif i + LEAD_MS > LATEST_START or u > LATEST_START:
                reason = "latest_start_lead_lt_300s"
            else:
                n_candidates += 1
                potential = True
                continue
            first[reason] += 1
        candidate_events += int(potential)
    need(n_updates == n_candidates + sum(first.values()), "internal_count_reconciliation")
    october = sum(origin >= TARGET_START for origin, _, _ in events)
    return {
        "status": "necessary_screen_complete",
        "stage": "proxy_clock_eligibility_only",
        "canonical_events": len(events),
        "october_origin_proxy_events": october,
        "october_origin_proxy_matches_nonatomic_count_19": october == 19 if expected_count == EXPECTED_COUNT else None,
        "prior_alias_reserved_events": reserved_events,
        "unreserved_events_with_update": unreserved_with_updates,
        "update_products": n_updates,
        "delete_products": n_deletes,
        "potential_update_products": n_candidates,
        "canonical_events_with_potential_updates": candidate_events,
        "first_update_exclusions": dict(first),
        "prior_reservation_completeness_asserted": True,
        "prior_reservation_completeness_independently_verified": False,
        "historical_original_issuance_verified": False,
        "exact_original_window_start_verified": False,
        "complete_prior_geometry_time_overlap_verified": False,
        "full_score_eligibility_verified": False,
        "forecast_values_read": False,
        "target_values_read": False,
        "assessment_score": None,
        "limitations": (
            "Necessary current-origin proxy and latest possible start only; "
            "metadata assertions and published hashes are not authenticated original issue bytes. "
            "Original source/version, creation and catalog cutoff, actual target window, "
            "exact reporting cells, prior geometry/time overlap and causal clocks require another gate. "
            "DELETE is a status count, not proof of a distinct withdrawn historical forecast."
        ),
    }


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def strict_loads(payload):
    try:
        return json.loads(payload.decode("utf-8"), object_pairs_hook=unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite_json")))
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("invalid_json_encoding_or_syntax") from None


def bounded_read(path, cap):
    need(path.is_file() and not path.is_symlink(), "not_regular_file")
    need(path.stat().st_size <= cap, "input_size_cap_exceeded")
    with path.open("rb") as handle:
        payload = handle.read(cap + 1)
    need(len(payload) <= cap, "input_size_cap_exceeded")
    return payload


def verify_count_receipt():
    raw = bounded_read(COUNT_RECEIPT, 8192)
    need(hashlib.sha256(raw).hexdigest() == COUNT_SHA, "count_receipt_pin_mismatch")
    result = strict_loads(raw)
    records = result["records"]
    matching = [r for r in records if r["window"] == "jan_oct" and r["mode"] == "with_deleted"]
    need(len(matching) == 1 and matching[0]["status"] == "ok"
         and matching[0]["http_status"] == 200 and type(matching[0]["count"]) is int
         and matching[0]["count"] == EXPECTED_COUNT,
         "count_receipt_expected_inventory_mismatch")


def run(metadata_path, prior_path, lock_path=LOCK):
    """Return a redacted aggregate result or a fail-closed gate receipt."""
    result = {
        "status": "blocked", "stage": "input_lock",
        "metadata_bytes_read": False, "prior_reservation_bytes_read": False,
        "metadata_values_read": False, "prior_reservation_values_read": False,
        "forecast_values_read": False, "target_values_read": False,
        "assessment_score": None, "historical_original_issuance_verified": False,
    }
    try:
        verify_count_receipt()
        need(lock_path.is_file() and not lock_path.is_symlink(),
             "missing_precommitted_authorized_input_lock")
        lock = strict_loads(bounded_read(lock_path, 8192))
        exact_keys(lock, LOCK_KEYS, "invalid_input_lock_schema")
        need(lock["source_count_ledger_sha256"] == COUNT_SHA
             and lock["metadata_authorized"] is True
             and lock["prior_reservation_provenance_complete"] is True
             and sha(lock["metadata_sha256"]) and sha(lock["prior_reservations_sha256"]),
             "invalid_input_lock_or_authorization")
        result["stage"] = "external_input_hash_gate"
        metadata_path, prior_path = external(metadata_path), external(prior_path)
        need(metadata_path != prior_path, "input_path_collision")
        need(metadata_path.is_file() and prior_path.is_file(),
             "missing_authorized_metadata_or_prior_reservation_inventory")
        result["metadata_bytes_read"] = True
        metadata_raw = bounded_read(metadata_path, MAX_BYTES)
        need(hashlib.sha256(metadata_raw).hexdigest() == lock["metadata_sha256"],
             "metadata_input_hash_mismatch")
        result["prior_reservation_bytes_read"] = True
        prior_raw = bounded_read(prior_path, MAX_BYTES)
        need(hashlib.sha256(prior_raw).hexdigest() == lock["prior_reservations_sha256"],
             "prior_reservation_input_hash_mismatch")
        result["stage"] = "strict_metadata_schema"
        result["metadata_values_read"] = True
        metadata = strict_loads(metadata_raw)
        result["prior_reservation_values_read"] = True
        prior = strict_loads(prior_raw)
        result.update(screen(metadata, prior, expected_count=EXPECTED_COUNT))
    except ValueError as exc:
        # Only known, internally defined codes (never include source payloads).
        code = str(exc)
        result["error_code"] = code if re.fullmatch(r"[a-z0-9_]{1,100}", code) else "input_validation_failed"
    except (OSError, RuntimeError, KeyError, TypeError, OverflowError):
        result["error_code"] = "input_or_receipt_validation_failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("prior_reservations", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = external(args.out)
    need(not out.exists(), "fresh_output_required")
    result = run(args.metadata, args.prior_reservations)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(result["status"], result["stage"])
    return 0 if result["status"] == "necessary_screen_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
