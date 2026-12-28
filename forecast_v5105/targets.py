"""Acquire only the fixed November 2024 final GCMT file, hash-only.

The metadata-only HEAD stage may be executed before assessment, but the
acquisition stage requires its committed successful HEAD receipt, a committed
forecast-gate receipt and exact source receipts. Never parse target records
here. No alternate paths, redirects, or unpinned catalog versions.
"""
import argparse
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

from forecast_v5104 import acquire as source

URL = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/NEW_MONTHLY/2024/nov24.ndk"
NAME = "nov24.ndk"
SOURCE_LEDGER_SHA256 = "5d0030a611f513c78edb57ca27fd936e97ca8e6addcdbdf2242e1eea9a2c792c"
CAP = 10 << 20
HEADERS = source.HEADERS
need = source.need


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked_ledger(path, sha):
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), "missing or symlink receipt")
    b = p.read_bytes()
    need(len(sha) == 64 and hashlib.sha256(b).hexdigest() == sha,
         "committed ledger digest mismatch")
    return json.loads(b)


def write_receipt(out, result):
    with out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def headers_of(response):
    h = response.headers
    return {"http_status": response.status, "final_url": response.geturl(),
            "content_length": h.get("Content-Length"),
            "content_encoding": h.get("Content-Encoding"),
            "etag": h.get("ETag"), "last_modified": h.get("Last-Modified")}


def validate_headers(row):
    need(row["http_status"] == 200 and row["final_url"] == URL,
         "unexpected monthly response or redirect")
    need(row["content_encoding"] in (None, "identity"), "unexpected content encoding")
    length = row["content_length"]
    need(isinstance(length, str) and length.isdecimal() and 0 < int(length) <= CAP,
         "missing or invalid monthly content length")
    etag = row["etag"]
    need(isinstance(etag, str) and len(etag) >= 3 and etag.startswith('"') and etag.endswith('"'),
         "missing or weak monthly ETag")
    modified = row["last_modified"]
    need(isinstance(modified, str) and parsedate_to_datetime(modified).tzinfo is not None,
         "missing or invalid monthly Last-Modified")
    return int(length)


def head(out, opener=None):
    """Acquire transport metadata only: deliberately never call read()."""
    out = source.external(out)
    need(not out.exists(), "fresh HEAD receipt required")
    row = {"file": NAME, "url": URL}
    receipt = {"status": "blocked", "stage": "target_head_only",
               "target_payload_fetched": False, "target_values_parsed": False,
               "target_values_read": False, "assessment_score": None,
               "records": [row]}
    opener = opener or urllib.request.build_opener(source.NoRedirect())
    try:
        with opener.open(urllib.request.Request(URL, method="HEAD", headers=HEADERS),
                         timeout=60) as r:
            row.update(headers_of(r))
            validate_headers(row)
        row["status"] = "ok"
        receipt.update(status="metadata_complete", stage="await_target_metadata_ledger_commit")
    except Exception as exc:
        row.update(status="failed", error_type=type(exc).__name__,
                   error=str(exc)[:300], http_status=getattr(exc, "code", row.get("http_status")))
        receipt.update(error_type=type(exc).__name__, error=str(exc)[:300])
    write_receipt(out, receipt)
    return receipt


def verify_source(source_cache, source_ledger):
    a = locked_ledger(source_ledger, SOURCE_LEDGER_SHA256)
    need(a.get("status") == "acquisition_complete" and a.get("target_values_read") is False
         and a.get("rate_values_read") is False and a.get("calibration_values_read") is False
         and a.get("assessment_score") is None, "invalid V5.104 source gate")
    rows = a["records"]
    need(len(rows) == len(source.SPECS) and {r["file"] for r in rows} == set(source.SPECS),
         "unexpected source inventory")
    for r in rows:
        name = r["file"]
        need(r["status"] == "ok" and r["url"] == source.SPECS[name]["url"] and
             r["final_url"] == r["url"] and r["http_status"] == 200, "invalid source record")
        source.verify_file(source_cache / name, r)


def hash_stream(payload, out, length):
    sha = hashlib.sha256()
    total = 0
    while True:
        b = payload.read(min(1 << 20, length-total+1))
        if not b:
            break
        total += len(b)
        need(total <= length, "target exceeds pinned byte length")
        sha.update(b)
        out.write(b)
    need(total == length, "target byte length mismatch")
    return {"bytes": total, "sha256": sha.hexdigest()}


def run(source_cache, cache, source_ledger, forecast_ledger, forecast_sha,
        metadata_ledger, metadata_sha, out, opener=None):
    source_cache, cache, out = map(source.external, (source_cache, cache, out))
    need(source_cache.is_dir() and not cache.exists() and not out.exists(),
         "source cache and fresh target cache/receipt required")
    need(source_cache != cache and source_cache not in cache.parents and cache not in source_cache.parents,
         "target cache must be separate from source cache")
    need(out not in (source_cache, cache) and source_cache not in out.parents and cache not in out.parents,
         "receipt must be outside both caches")
    receipt = {"status": "blocked", "stage": "target_hash_only",
               "source_ledger_sha256": SOURCE_LEDGER_SHA256, "forecast_ledger_sha256": forecast_sha,
               "metadata_ledger_sha256": metadata_sha, "source_cache_verified": False,
               "target_values_read": False, "target_values_parsed": False, "assessment_score": None,
               "provenance_limit": "Frozen HTTP metadata and current SHA256 identify downloaded final monthly bytes only, not issue-time report history or original release proof.",
               "records": []}
    try:
        verify_source(source_cache, source_ledger)
        receipt["source_cache_verified"] = True
        f = locked_ledger(forecast_ledger, forecast_sha)
        need(f.get("status") == "forecast_gate_passed" and f.get("source_ledger_sha256") == SOURCE_LEDGER_SHA256
             and f.get("target_values_read") is False and f.get("assessment_score") is None,
             "forecast gate not passed")
        m = locked_ledger(metadata_ledger, metadata_sha)
        need(m.get("status") == "metadata_complete" and m.get("stage") == "await_target_metadata_ledger_commit"
             and m.get("target_payload_fetched") is False and m.get("target_values_parsed") is False
             and m.get("target_values_read") is False and m.get("assessment_score") is None,
             "metadata gate not passed")
        need(len(m["records"]) == 1, "invalid monthly metadata inventory")
        pin = m["records"][0]
        need(pin["file"] == NAME and pin["url"] == URL and pin["status"] == "ok",
             "unexpected monthly metadata receipt")
        length = validate_headers(pin)
        cache.mkdir(mode=0o700)
        row = {"file": NAME, "url": URL}
        receipt["records"].append(row)
        part = cache / (NAME + ".part")
        opener = opener or urllib.request.build_opener(source.NoRedirect())
        try:
            with opener.open(urllib.request.Request(URL, method="GET", headers=HEADERS),
                             timeout=120) as r:
                observed = headers_of(r)
                row.update(observed)
                validate_headers(row)
                need(all(pin[k] == v for k, v in observed.items()),
                     "monthly metadata changed since HEAD")
                with part.open("xb") as dst:
                    row.update(hash_stream(r, dst, length))
            part.chmod(0o600)
            part.rename(cache / NAME)
            row["status"] = "ok"
            receipt.update(status="acquisition_complete", stage="await_target_ledger_commit")
        except Exception as exc:
            part.unlink(missing_ok=True)
            row.update(status="failed", error_type=type(exc).__name__,
                       error=str(exc)[:300], http_status=getattr(exc, "code", row.get("http_status")))
            raise
    except Exception as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc)[:300])
    write_receipt(out, receipt)
    return receipt


def verify_target(path, row):
    p = source.external(path)
    need(p.name == NAME and p.is_file() and not p.is_symlink(), "unexpected target file")
    need(row.get("file") == NAME and row.get("url") == URL and row.get("status") == "ok",
         "invalid target receipt")
    length = validate_headers(row)
    need(type(row.get("bytes")) is int and row["bytes"] == length and p.stat().st_size == length
         and digest(p) == row.get("sha256"), "target bytes changed")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("head", help="metadata only, no payload")
    h.add_argument("out", type=Path)
    g = sub.add_parser("get", help="frozen hash-only acquisition after all gates are committed")
    for k in ("source_cache", "cache", "source_ledger", "forecast_ledger"):
        g.add_argument(k, type=Path)
    g.add_argument("forecast_sha")
    g.add_argument("metadata_ledger", type=Path)
    g.add_argument("metadata_sha")
    g.add_argument("out", type=Path)
    args = parser.parse_args()
    d = head(args.out) if args.cmd == "head" else run(
        args.source_cache, args.cache, args.source_ledger, args.forecast_ledger, args.forecast_sha,
        args.metadata_ledger, args.metadata_sha, args.out)
    print(d["status"], d["stage"], d.get("error"))
    return 0 if d["status"] in ("metadata_complete", "acquisition_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
