"""V5.112: aggregate-only current-origin age-ceiling diagnostic, no forecast or labels."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import build_opener

from forecast_v596.acquire import external, need
from forecast_v5110 import probe as v110

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "results/v5.110/counts.json"
RECEIPT_SHA256 = "b0d86d52efb75a71d07433eec6f501e031e18e7d11c57e748d9843bf5c5c201a"
PIN_COUNTS = {"ordinary": 0, "with_deleted": 131, "deleted_only": 0}
WINDOW = "jan_to_age_ceiling"
START = "2024-01-01T00:00:00.000Z"
LATEST_START = datetime(2024, 10, 2, tzinfo=timezone.utc)
AGE = timedelta(days=60)
LEAD = timedelta(seconds=300)
END = (LATEST_START - AGE - LEAD).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def prior_counts(path=RECEIPT):
    """Return known count scalars only after strict exact-byte prior receipt verification."""
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "missing prior receipt")
    with path.open("rb") as stream:
        payload = stream.read(v110.CAP)
    need(len(payload) < v110.CAP and hashlib.sha256(payload).hexdigest() == RECEIPT_SHA256,
         "prior receipt hash mismatch")
    receipt = json.loads(payload.decode("utf-8"), object_pairs_hook=v110.unique_object)
    need(receipt["status"] == "count_metadata_complete"
         and receipt["successful_counts"] == 6
         and receipt["requests_attempted"] == 6
         and receipt["event_rows_read"] is False
         and receipt["forecast_values_read"] is False
         and receipt["target_values_read"] is False
         and receipt["assessment_score"] is None, "invalid prior receipt")
    full = [r for r in receipt["records"] if r["window"] == "jan_oct"]
    need(len(full) == 3, "invalid prior full-window count triplet")
    result = {}
    for r in full:
        need(r["mode"] not in result and r["status"] == "ok" and type(r["count"]) is int,
             "invalid prior count row")
        result[r["mode"]] = r["count"]
    need(result == PIN_COUNTS, "prior count scalars differ")
    return result


def urls():
    need(END == "2024-08-02T23:55:00.000Z", "unexpected derived age ceiling")
    for mode, flag in v110.MODES.items():
        p = {"format": "geojson", "producttype": "oaf", "starttime": START, "endtime": END}
        if flag is not None:
            p["includedeleted"] = flag
        yield WINDOW, mode, v110.BASE + "?" + urlencode(p)


def compare(rows, full):
    observed = {r["mode"]: r["count"] for r in rows if r["status"] == "ok"}
    truncated_le_full = {
        mode: observed[mode] <= full[mode] if mode in observed else None
        for mode in v110.MODES}
    # A point observation of current-origin count is not an immutable bound on
    # event-level historical eligibility. Difference is explicitly non-atomic.
    inclusive = observed.get("with_deleted")
    comparable = inclusive is not None and inclusive <= full["with_deleted"]
    return {
        "age_window_counts_le_prior_full_window_by_mode": truncated_le_full,
        "with_deleted_current_origin_proxy_age_ceiling_count": inclusive,
        "with_deleted_non_atomic_prior_full_minus_age_count":
            full["with_deleted"] - inclusive if comparable else None,
        "with_deleted_non_atomic_age_fraction_of_prior_count":
            inclusive / full["with_deleted"] if comparable else None,
        "all_mode_counts_available": len(observed) == 3,
        "ordinary_plus_deleted_only_equals_with_deleted":
            observed["ordinary"] + observed["deleted_only"] == observed["with_deleted"]
            if len(observed) == 3 else None,
    }


def probe(opener=None, *, receipt_path=RECEIPT):
    result = {
        "status": "blocked", "stage": "prior_receipt_gate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prior_receipt_sha256": RECEIPT_SHA256,
        "current_origin_start_inclusive": START,
        "current_origin_age_ceiling_inclusive": END,
        "latest_target_window_start_utc": LATEST_START.isoformat(),
        "minimum_age_days": AGE.days, "minimum_index_lead_seconds": int(LEAD.total_seconds()),
        "forecast_values_read": False, "target_values_read": False, "event_rows_read": False,
        "event_level_endpoint_requested": False, "event_records_used": False,
        "historical_original_issuance_verified": False, "assessment_score": None,
        "requests_attempted": 0, "successful_counts": 0, "records": [],
        "limitations": (
            "The age ceiling follows latest possible original start minus minimum "
            "publication lead minus minimum age at update. Count(s) reflect current "
            "preferred origin and current ComCat OAF association, so historically revised "
            "origins, missing products, and mutable association undermine historical "
            "interpretation. This is only a current-origin proxy-age upper count for "
            "candidate event associations within the fixed Jan-Oct discovery interval, "
            "not a count of distinct forecasts, archived products, eligible issues or "
            "targets. Prior and current queries are not atomic; differences/fractions "
            "are descriptive only, not population estimates. No product, clock, outcome, "
            "alias, geometry, overlap, or historical issuance verified."
        ),
    }
    try:
        full = prior_counts(receipt_path)
    except (OSError, ValueError, KeyError, TypeError):
        result["error_code"] = "prior_receipt_missing_invalid_or_hash_mismatch"
        return result
    result["prior_full_window_counts"] = full
    result["stage"] = "aggregate_current_origin_age_ceiling_count_only"
    opener = opener or build_opener(v110.NoRedirect())
    rows = [v110.one(opener, window, mode, url) for window, mode, url in urls()]
    n = sum(r["status"] == "ok" for r in rows)
    unexpected = sum(r.get("failure_stage") == "bounded_count_parse" for r in rows)
    result.update(
        status="count_metadata_complete" if n == 3 else "blocked",
        requests_attempted=len(rows), successful_counts=n, records=rows,
        event_rows_read=None if unexpected else False,
        unexpected_body_responses=unexpected,
        comparisons=compare(rows, full),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = external(args.out)
    need(not out.exists(), "fresh output required")
    result = probe()
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(result["status"], result["successful_counts"], "/", result["requests_attempted"])
    return 0 if result["status"] == "count_metadata_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
