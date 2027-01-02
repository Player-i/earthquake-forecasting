"""One fixed documented WFS repair; hash-copy original sources/FDSN only.

Invoke only after the V5.102 protocol, this implementation, and old-target
aggregate diagnostic are committed. No parsing/score. Immutable exact old
receipt digests prevent an unnoticed change to either comparison cohort.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.parse
import urllib.request

from forecast_v5100 import acquire as source
from forecast_v5100 import targets as old

WFS = "https://wfs.geonet.org.nz/geonet/ows?" + urllib.parse.urlencode({
    "service": "WFS", "version": "1.0.0", "request": "GetFeature",
    "typeName": "geonet:quake_search_v1", "outputFormat": "csv", "maxFeatures": "20000",
    "cql_filter": "origintime>='2026-07-01' AND origintime<'2026-11-01' AND magnitude>=4.9 AND eventtype=earthquake",
})
FDSN = old.FDSN
SOURCES = {"targets.csv": WFS, "targets.xml": FDSN}
CAP = old.CAP
SOURCE_LEDGER_SHA256 = "07c9e57d8d9aed9ea2dd39eef056331d992da9aa5d4d72a00f2b145969bde1ea"
FORECAST_LEDGER_SHA256 = "e520be716be2e9bf63ea2b54b0bb8ea87cb9b902c1f7a06ff4f1859b199e48ac"
OLD_TARGET_LEDGER_SHA256 = "f107d1f093bb1d3b9d2e00a394d1c5b77d2ad54133fae683f93b123e0f5721ba"
need = source.need


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked_ledger(path, expected):
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), "missing/symlink ledger")
    b = p.read_bytes()
    need(hashlib.sha256(b).hexdigest() == expected, "committed ledger digest mismatch")
    return json.loads(b)


def inventory(records, names):
    need(len(records) == len(names) and {r["file"] for r in records} == set(names), "receipt inventory mismatch")
    return {r["file"]: r for r in records}


def target_check(cache, row):
    name = row["file"]
    p = source.external(cache / name)
    need(name in old.SOURCES and row.get("url") == old.SOURCES[name] and row.get("status") == "ok"
         and row.get("http_status") == 200 and type(row.get("bytes")) is int and 0 < row["bytes"] <= CAP,
         "unexpected prior target receipt")
    need(p.is_file() and not p.is_symlink() and p.stat().st_size == row["bytes"]
         and sha(p) == row["sha256"], "prior target bytes changed")
    return p


def copy_exact(src, dst):
    need(src.is_file() and not src.is_symlink() and not dst.exists(), "invalid copy path")
    with src.open("rb") as f, dst.open("xb") as g:
        shutil.copyfileobj(f, g, length=1 << 20)
    dst.chmod(0o600)


def run(old_cache, cache, source_ledger, forecast_ledger, old_target_ledger, out):
    old_cache, cache, out = map(source.external, (old_cache, cache, out))
    need(old_cache.is_dir() and not cache.exists() and not out.exists(), "old cache and fresh new paths required")
    need(old_cache != cache and old_cache not in cache.parents and cache not in old_cache.parents,
         "new cache must be separate")
    need(out not in (old_cache, cache) and old_cache not in out.parents and cache not in out.parents,
         "receipt must be outside both caches")
    rows = []
    receipt = {
        "status": "blocked", "stage": "target_hash_only", "target_values_parsed": False,
        "assessment_score": None, "forecast_ledger_sha256": FORECAST_LEDGER_SHA256,
        "source_ledger_sha256": SOURCE_LEDGER_SHA256,
        "prior_target_ledger_sha256": OLD_TARGET_LEDGER_SHA256, "old_target_ledger_sha256": OLD_TARGET_LEDGER_SHA256,
        "old_WFS_receipt_verified": False, "old_FDSN_receipt_verified": False,
        "FDSN_refetched": False, "source_copy_verified": False, "records": rows,
    }
    try:
        a = locked_ledger(source_ledger, SOURCE_LEDGER_SHA256)
        f = locked_ledger(forecast_ledger, FORECAST_LEDGER_SHA256)
        t = locked_ledger(old_target_ledger, OLD_TARGET_LEDGER_SHA256)
        need(a.get("status") == "acquisition_complete" and a.get("rate_values_read") is False
             and a.get("calibration_values_read") is False and a.get("target_values_read") is False,
             "source gate")
        need(f.get("status") == "forecast_gate_passed" and f.get("source_ledger_sha256") == SOURCE_LEDGER_SHA256
             and f.get("target_values_read") is False and f.get("assessment_score") is None,
             "forecast gate")
        need(t.get("status") == "acquisition_complete" and t.get("source_ledger_sha256") == SOURCE_LEDGER_SHA256
             and t.get("forecast_ledger_sha256") == FORECAST_LEDGER_SHA256 and t.get("target_values_parsed") is False
             and t.get("assessment_score") is None, "old target gate")
        old_rows = inventory(t["records"], old.SOURCES)
        target_check(old_cache, old_rows["targets.csv"])
        receipt["old_WFS_receipt_verified"] = True
        prior_fdsn = target_check(old_cache, old_rows["targets.xml"])
        receipt["old_FDSN_receipt_verified"] = True
        src_rows = inventory([r for r in a["records"] if r.get("status") == "ok"], source.SPECS)
        cache.mkdir(mode=0o700)
        for name in source.SPECS:
            p = old_cache / name
            r = src_rows[name]
            need(r["url"] in source.paths(name), "unexpected source URL")
            actual = source.verify_file(p)
            need(all(r[k] == v for k, v in actual.items()), "old source receipt mismatch")
            copy_exact(p, cache / name)
            need(source.verify_file(cache / name) == actual, "source copy changed")
        receipt["source_copy_verified"] = True
        copy_exact(prior_fdsn, cache / "targets.xml")
        target_check(cache, old_rows["targets.xml"])
        rows.append(dict(old_rows["targets.xml"]))  # exact byte-for-byte receipt fields
        row = {"file": "targets.csv", "url": WFS}
        rows.append(row)
        try:
            with urllib.request.build_opener(old.NoRedirect()).open(urllib.request.Request(
                WFS, headers={"User-Agent": "NZ CSEP archive research/1.0", "Accept-Encoding": "identity"}
            ), timeout=60) as r:
                row["http_status"] = r.status
                need(r.status == 200 and r.headers.get("Content-Encoding", "identity") == "identity",
                     "WFS response contract")
                b = r.read(CAP + 1)
            need(0 < len(b) <= CAP, "WFS response byte length")
            p = cache / "targets.csv"
            with p.open("xb") as d:
                d.write(b)
            p.chmod(0o600)
            row.update(status="ok", bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
        except Exception as e:
            row.update(status="failed", error_type=type(e).__name__, error=str(e)[:300],
                       http_status=getattr(e, "code", row.get("http_status")))
            raise
        receipt.update(status="acquisition_complete", stage="await_target_ledger_commit")
    except Exception as e:
        receipt.update(error_type=type(e).__name__, error=str(e)[:300])
    with out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old_cache", "cache", "source_ledger", "forecast_ledger", "old_target_ledger", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    d = run(a.old_cache, a.cache, a.source_ledger, a.forecast_ledger, a.old_target_ledger, a.out)
    print(d["status"], d.get("error"))
    raise SystemExit(0 if d["status"] == "acquisition_complete" else 1)
