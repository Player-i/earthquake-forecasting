"""V5.82 fixes only two V5.78 source URLs; no forecast values or scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forecast_v578 import audit_source as frozen

REPAIRS = {
    f"{version}_postprocess_web_export.py":
    (f"{frozen.RAW}/cseptesting/floatcsep/{commit}/floatcsep/postprocess/web/export.py", frozen.EXPORT[version])
    for version, commit in frozen.FLOATCSEP.items()
}
GIT_NAMES = {f"{label}_{kind}.json" for label in ("early", "config", "derived")
             for kind in ("commit", "root", "california_tree")}
INHERITED = (set(frozen.SOURCES) - set(REPAIRS)) | GIT_NAMES


def _prior_rows(report):
    if report["status"] != "blocked" or report["assessment_score"] is not None or report["actual_artifact_transform_authenticated"] is not False:
        raise ValueError("expected blocked V5.78 report")
    rows = {row["name"]: row for row in report["source_access"]}
    if len(rows) != len(report["source_access"]) or set(rows) != INHERITED | set(REPAIRS):
        raise ValueError("unexpected V5.78 access inventory")
    for name in INHERITED:
        if rows[name]["status"] != "ok":
            raise ValueError(f"inherited object not successfully authenticated: {name}")
    for name in REPAIRS:
        row = rows[name]
        if (row["status"] != "blocked" or row["url"] != frozen.SOURCES[name][0]
                or RAW_404 not in row.get("error", "")):
            raise ValueError(f"unexpected prior exporter status: {name}")
    return rows


RAW_404 = "HTTP Error 404"


def _copy_verified(source, destination, row):
    body = source.read_bytes()
    if frozen.sha256(body) != row["sha256"] or len(body) != row["size"]:
        raise ValueError(f"prior cached source digest mismatch: {source.name}")
    destination.write_bytes(body)


def run(prior_report, prior_cache, cache, collect=False):
    report = {"status": "blocked", "actual_artifact_transform_authenticated": False,
              "assessment_score": None, "repair_access": [], "errors": []}
    try:
        prior = prior_report.read_bytes()
        report["prior_v578_report_sha256"] = frozen.sha256(prior)
        rows = _prior_rows(json.loads(prior))
        if prior_cache.resolve() == cache.resolve():
            raise ValueError("repair cache must not overwrite V5.78 cache")
        cache.mkdir(parents=True, exist_ok=True)
        for name in sorted(INHERITED):
            _copy_verified(prior_cache / name, cache / name, rows[name])
        report["inherited_source_count"] = len(INHERITED)
        errors = report["errors"]
        for name, (url, digest) in REPAIRS.items():
            try:
                frozen._fetch(url, cache, name, collect, report["repair_access"], digest)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        # Keep the V5.78 analysis unchanged, substituting only the exact
        # two corrected raw URLs during offline replay of the audit.
        original = frozen.SOURCES
        frozen.SOURCES = {**original, **REPAIRS}
        try:
            result = frozen.run(cache, collect=False)
        finally:
            frozen.SOURCES = original
        report["replayed_source_audit"] = result
        if not errors and not result["errors"]:
            report["status"] = result["status"]
        else:
            errors.extend(result["errors"])
    except Exception as exc:
        report["errors"].append(str(exc))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior_report", type=Path)
    p.add_argument("prior_cache", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    result = run(args.prior_report, args.prior_cache, args.cache, args.collect)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["status"])
