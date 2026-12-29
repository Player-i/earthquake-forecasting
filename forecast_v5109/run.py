"""Verify the sealed V5.108 forecast and score only a committed target receipt.

No network activity. This runner accepts separately authorized, exact local
source and assessment artifacts outside the repository. The target receipt
and hash lock must be committed before any assessment parse. No payloads,
maps, event identifiers, daily or geographic rows enter any exported ledger.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import re

from forecast_v5105 import targets, verify
from forecast_v5108 import ndk, prepare
from forecast_v5109 import score

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LEDGER = ROOT / "results/v5.104/acquisition.json"
FORECAST_LEDGER = ROOT / "results/v5.108/forecast.json"
METADATA_LEDGER = ROOT / "results/v5.107/target-head.json"
TARGET_RECEIPT = ROOT / "results/v5.109/target.json"
TARGET_LOCK = ROOT / "results/v5.109/target-lock.json"
FORECAST_SHA = "0115238d1d96841e1624ab344bb0485df62719e9f3166527d30524136afcad33"
METADATA_SHA = "5fddea45e37662d59d01aaa8e53e7b4b397c1073b1fda06a067abd51dd0037b8"
SOURCE_SHA = prepare.SOURCE_SHA
need = targets.need


def frozen_metadata():
    meta = targets.locked_ledger(METADATA_LEDGER, METADATA_SHA)
    need(meta["status"] == "metadata_complete" and meta["stage"] == "await_target_metadata_ledger_commit"
         and meta["target_payload_fetched"] is False and meta["target_values_parsed"] is False
         and meta["target_values_read"] is False and meta["assessment_score"] is None,
         "invalid frozen target metadata ledger")
    need(len(meta["records"]) == 1, "unexpected target metadata inventory")
    pin = meta["records"][0]
    need(pin["file"] == targets.NAME and pin["url"] == targets.URL and pin["status"] == "ok",
         "target metadata identity changed")
    need(targets.validate_headers(pin) == 74115
         and pin["etag"] == '"12183-62fc3251b82ac"'
         and pin["last_modified"] == "Fri, 07 Mar 2025 16:30:47 GMT",
         "target metadata changed from prior frozen receipt")
    mature = datetime.combine(prepare.END, datetime.min.time(), tzinfo=timezone.utc) + timedelta(days=28)
    need(parsedate_to_datetime(pin["last_modified"]) >= mature, "target release maturity gate failed")
    return pin


def source_gate(cache):
    cache = prepare.external(cache)
    # Verify identity before interpreting any source values.
    expected = targets.locked_ledger(FORECAST_LEDGER, FORECAST_SHA)
    need(expected["status"] == "forecast_gate_passed" and expected["target_values_read"] is False
         and expected["assessment_score"] is None, "invalid frozen forecast ledger")
    need(cache.is_dir() and all((cache / name).is_file() for name in prepare.acquire.SPECS),
         "missing pinned GEAR1 and/or historical GCMT source files")
    targets.verify_source(cache, SOURCE_LEDGER)
    g, arms, actual = prepare.prepare(cache, SOURCE_LEDGER)
    need(actual == expected, "reproduced forecast ledger differs from V5.108")
    need(set(arms) == {"baseline", "candidate", "quarter"}, "frozen model arm inventory differs")
    need(prepare.CAL_END <= prepare.START and prepare.NDAYS == 30, "calibration and target calendar gate")
    return g, arms, actual


def verify_acquisition(target_path, pin):
    # Missing commit-controlled lock is a deliberate hard stop, not a cue to
    # infer a SHA from an unverified local payload.
    need(TARGET_LOCK.is_file() and not TARGET_LOCK.is_symlink(), "target receipt hash lock absent")
    lock = json.loads(TARGET_LOCK.read_bytes())
    need(set(lock) == {"target_receipt_sha256"}, "unexpected target receipt lock schema")
    sha = lock["target_receipt_sha256"]
    need(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha), "invalid committed target receipt SHA")
    r = targets.locked_ledger(TARGET_RECEIPT, sha)
    need(r["status"] == "acquisition_complete" and r["stage"] == "await_target_ledger_commit"
         and r["source_ledger_sha256"] == SOURCE_SHA and r["forecast_ledger_sha256"] == FORECAST_SHA
         and r["metadata_ledger_sha256"] == METADATA_SHA and r["source_cache_verified"] is True
         and r["target_values_read"] is False and r["target_values_parsed"] is False
         and r["assessment_score"] is None, "target receipt gate failed")
    need(len(r["records"]) == 1, "unexpected target receipt inventory")
    row = r["records"][0]
    need(all(row.get(k) == pin[k] for k in ("file", "url", "final_url", "http_status",
         "content_length", "content_encoding", "etag", "last_modified", "status")),
         "target acquisition does not match frozen metadata")
    return targets.verify_target(target_path, row), sha


def target_counts(path, grid, arms):
    # Full nominal reference UTC days; never omit empty days or use centroid shift.
    rows = [Counter() for _ in range(prepare.NDAYS)]
    audit = Counter()
    total = 0
    for e in ndk.read_ndk(path, start=prepare.START, end=prepare.END,
                          source_start=prepare.START, source_end=prepare.END,
                          clock_audit=audit):
        total += 1
        index = (e.origin.date() - prepare.START).days
        need(0 <= index < len(rows), "target date outside frozen month")
        key = grid.key(e)
        if key is not None:
            need(all(key in p and p[key] > 0 for p in arms.values()),
                 "occupied eligible target outside positive common support")
            rows[index][key] += 1
    need(total > 0, "empty target source")
    return rows, {"total_final_monthly_records": total,
                  "eligible_reports": sum(sum(row.values()) for row in rows),
                  "reference_clock_same_day_carry_records": audit["same_day_carries"]}


def independently_verify(primary, arms, daily_counts, mean):
    verified_baseline = verify.verify(primary, arms, daily_counts, mean)
    # Use the explicit prior contrast for candidate/quarter, and reverse
    # quarter vs baseline to verify the rest of the quarter-reference schema.
    reverse = {}
    q = primary["contrasts"]["quarter"]
    for name in ("joint", "count", "spatial", "conditional_magnitude"):
        reverse[f"delta_{name}"] = -q[f"delta_{name}"]
    reverse["gain_per_event"] = 1 / q["gain_per_event"] if q["gain_per_event"] is not None else None
    against_quarter = {**primary,
        "contrasts": {"baseline": reverse, "candidate": primary["candidate_vs_quarter"]}}
    verified_quarter = verify.verify(against_quarter, arms, daily_counts, mean, baseline="quarter")
    return {"baseline_reference": verified_baseline, "quarter_reference": verified_quarter}


def evaluate(cache, target, state):
    pin = frozen_metadata()
    state["stage"] = "source_forecast_reproduction"
    grid, arms, info = source_gate(cache)
    state["source_gate_verified"] = True
    state["stage"] = "target_receipt_and_hash_verification"
    target = prepare.external(target)
    cache = prepare.external(cache)
    need(target != cache and cache not in target.parents, "assessment and calibration paths overlap")
    path, target_sha = verify_acquisition(target, pin)
    state["target_receipt_sha256"] = target_sha
    state["target_bytes_verified"] = True
    state["stage"] = "target_parse"
    state["target_values_read"] = True
    days, reporting = target_counts(path, grid, arms)
    mean = info["calibration_reports"] / info["calibration_days"]
    need(math.isclose(mean*len(days), info["expected_count_all_arms"], rel_tol=1e-14),
         "frozen count exposure mismatch")
    state["stage"] = "primary_and_independent_scoring"
    primary = score.compute(arms, days, mean, width=grid.width)
    independent = independently_verify(primary, arms, days, mean)
    need(primary["events"] == reporting["eligible_reports"] and primary["days"] == prepare.NDAYS,
         "target report count or calendar mismatch")
    state.update(status="scored", stage="complete", assessment_score=primary,
                 reporting=reporting, independent_verification=independent)
    return state


def blocked_error(exc):
    # Explicitly generic for unexpected parser, OS, NumPy and target failures:
    # raw contents, paths, record ordinals and individual values must not leak.
    if isinstance(exc, ValueError):
        safe = str(exc)
        if safe in {
            "missing pinned GEAR1 and/or historical GCMT source files",
            "target receipt hash lock absent",
            "reproduced forecast ledger differs from V5.108",
            "target acquisition does not match frozen metadata",
            "occupied eligible target outside positive common support",
            "frozen count exposure mismatch",
            "independent Decimal aggregate mismatch",
            "target release maturity gate failed",
            "target bytes changed",
            "frozen source digest mismatch",
            "committed ledger digest mismatch",
        }:
            return safe
        if re.match(r"NDK record \d+:", safe):
            return "strict NDK source validation failed (record information withheld)"
    return "gate or scoring validation failed (details withheld)"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for command in ("check", "score"):
        p = sub.add_parser(command)
        p.add_argument("source_cache", type=Path)
        if command == "score":
            p.add_argument("target", type=Path)
        p.add_argument("out", type=Path)
    a = cli.parse_args()
    out = prepare.external(a.out)
    need(not out.exists(), "fresh output required")
    d = {"status": "blocked", "stage": "metadata", "source_gate_verified": False,
         "target_bytes_verified": False, "target_values_read": False, "assessment_score": None,
         "source_ledger_sha256": SOURCE_SHA, "forecast_ledger_sha256": FORECAST_SHA,
         "metadata_ledger_sha256": METADATA_SHA}
    try:
        if a.command == "check":
            frozen_metadata()
            d["stage"] = "source_forecast_reproduction"
            source_gate(a.source_cache)
            d.update(status="forecast_reproduced", stage="await_authorized_target_receipt",
                     source_gate_verified=True)
        else:
            evaluate(a.source_cache, a.target, d)
    except Exception as exc:
        d.update(status="blocked", error_type=type(exc).__name__, error=blocked_error(exc))
    targets.write_receipt(out, d)
    print(d["status"], d["stage"], d.get("error", ""))
    return 0 if d["status"] != "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
