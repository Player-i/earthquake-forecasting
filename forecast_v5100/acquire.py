"""Acquire only pinned, pre-assessment NZ catalog/forecast source bytes.

This is a hash-only stage: no CSV, geometry, forecast or target parsing.
Use only after freezing the experiment's protocol. No cached bytes in Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from forecast_v596.acquire import external, need, paths as old_paths

ROLLINS_COMMIT = "85ad7402a0efae01930cf9e495cec8a5117cc167"
ROLLINS_TREE = "3a4dfc1d2c44e69caa78ad18ec9d19e25a2f8f4d"
ROLLINS_RELEASE_UTC = "2025-09-24T03:22:09Z"
ROLLINS_NAME = "NZcat_EID_MLNZ20s_NZCMTs.csv"
ROLLINS_REPO = "https://github.com/earjcr1/NZ_icat2"
ROLLINS_URL = (
    f"https://raw.githubusercontent.com/earjcr1/NZ_icat2/{ROLLINS_COMMIT}/{ROLLINS_NAME}"
)
ROLLINS_COLUMNS = (
    "id", "eventtype", "year", "month", "day", "hour", "min", "sec",
    "lat_GN", "lon_GN", "depth_GN", "mag_GN",
)
MODEL_RECORD = "10.5281/zenodo.11082607"
MODEL_RELEASE_UTC = "2024-04-29T11:54:16.440598Z"
NODE_COMMIT = "ebf407b2dacfd14adb1b3717eb9c3f973613d043"
# Pins from the public Git tree for Rollins' commit and the immutable V5.96
# acquisition ledger. The latter was also authenticated from Zenodo/Git blobs.
# The incompatible Mw/centroid archive is deliberately not requested.
SPECS = {
    ROLLINS_NAME: (
        98944409, None,
        "d646180db4673cc2572729b2df99dccee0bd3c127d543dde7377606d6cc7b901",
        "a523921d314e99a2f00b619afed1f10c9fa47370",
    ),
    "nz5yrppe_c.dat": (
        14792985, "ce4b8f72f6abad42dabdd0564985806a",
        "5b278ab554f9eced1c2cc529dcecbae0b7ffea337d5439a12bba88fff0af348d",
        "afdc1ae39bbe2d30179034bd84ebee41da6d6780",
    ),
    "nz5yrsup_c.dat": (
        14789634, "8d6f4ace4f668b742a122974f87380e9",
        "a8a95dd6c36a538b6d87b2f414f22be362c8854596ec4c3e380310dc0ded25b6",
        "e3edb690b19c72560eba841a66bce96bcfbf3dec",
    ),
    "nz.testing.nodes.dat": (
        107831, "432aa32b19d1117d726afdcfbd51123c",
        "2a2f82fb0c3646b7f096b0c2a89ba92212888113e5924f0de79e3381962fb8e9",
        "c4e876b91c083bb14184826c37c0f69af2c31f8a",
    ),
}
HEADERS = {"User-Agent": "CSEP research metadata audit/1.0", "Accept-Encoding": "identity"}


def paths(name):
    need(name in SPECS, "unexpected source name")
    if name == ROLLINS_NAME:
        return [ROLLINS_URL, f"{ROLLINS_REPO}/raw/{ROLLINS_COMMIT}/{ROLLINS_NAME}"]
    return old_paths(name)


def hash_stream(name, stream, destination=None):
    """Bound reads by pinned length; return digests, never parse source values."""
    need(name in SPECS, "unexpected source name")
    n, pinned_md5, pinned_sha256, pinned_blob = SPECS[name]
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {n}\0".encode("ascii"))
    total = 0
    while True:
        chunk = stream.read(min(1 << 20, n - total + 1))
        if not chunk:
            break
        total += len(chunk)
        need(total <= n, "source is longer than pinned byte length")
        for h in (md5, sha256, blob):
            h.update(chunk)
        if destination is not None:
            destination.write(chunk)
    need(total == n, "source byte length mismatch")
    need(pinned_md5 is None or md5.hexdigest() == pinned_md5, "published md5 mismatch")
    need(sha256.hexdigest() == pinned_sha256, "pinned SHA256 mismatch")
    need(blob.hexdigest() == pinned_blob, "pinned Git blob mismatch")
    return {"bytes": total, "md5": md5.hexdigest(), "sha256": sha256.hexdigest(),
            "git_blob_sha1": blob.hexdigest()}


def verify_file(path):
    path = external(path)
    need(path.name in SPECS and path.is_file() and not path.is_symlink(),
         "unexpected source file")
    need(path.stat().st_size == SPECS[path.name][0], "source byte length mismatch")
    with path.open("rb") as src:
        return hash_stream(path.name, src)


def acquire(cache, out):
    cache, out = external(cache), external(out)
    need(cache != out and cache not in out.parents, "keep receipt outside source cache")
    need(not cache.exists() and not out.exists(), "fresh cache and receipt required")
    cache.mkdir(mode=0o700)
    rows = []
    result = {
        "status": "blocked", "stage": "source_only_hash",
        "rollins_commit": ROLLINS_COMMIT, "rollins_tree": ROLLINS_TREE,
        "rollins_release_utc": ROLLINS_RELEASE_UTC,
        "rollins_release_description": "Merging of GeoNet (EID), MLNZ20s, and NZ CMTs",
        "rollins_source_url": ROLLINS_URL, "rollins_fields": list(ROLLINS_COLUMNS),
        "model_record": MODEL_RECORD, "model_release_utc": MODEL_RELEASE_UTC,
        "node_commit": NODE_COMMIT,
        "rate_values_read": False, "calibration_values_read": False,
        "target_values_read": False, "assessment_score": None, "records": rows,
    }
    try:
        for name in SPECS:
            target = cache / name
            part = cache / (name + ".part")
            done = False
            for url in paths(name):
                row = {"file": name, "url": url}
                rows.append(row)
                try:
                    with urllib.request.urlopen(
                        urllib.request.Request(url, headers=HEADERS), timeout=120
                    ) as response, part.open("xb") as dst:
                        row.update(http_status=response.status,
                                   content_length=response.headers.get("Content-Length"),
                                   etag=response.headers.get("ETag"),
                                   last_modified=response.headers.get("Last-Modified"),
                                   final_url=response.geturl())
                        need(response.status == 200, "unexpected HTTP status")
                        need(response.headers.get("Content-Length") in (None, str(SPECS[name][0])),
                             "source declared length mismatch")
                        need(response.headers.get("Content-Encoding") in (None, "identity"),
                             "unexpected content encoding")
                        row.update(hash_stream(name, response, dst))
                    part.chmod(0o600)
                    part.rename(target)
                    row["status"] = "ok"
                    done = True
                    break
                except Exception as exc:
                    part.unlink(missing_ok=True)
                    row.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                               http_status=getattr(exc, "code", row.get("http_status")))
            need(done, f"source acquisition failed: {name}")
        result.update(status="acquisition_complete", stage="await_source_ledger_commit")
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
    with out.open("x") as receipt:
        json.dump(result, receipt, indent=2, allow_nan=False)
        receipt.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = acquire(args.cache, args.out)
    print(data["status"], data["stage"])
    raise SystemExit(0 if data["status"] == "acquisition_complete" else 1)
