"""Hash-only acquisition of published GEAR1 map and frozen preassessment GCMT.

No catalog records, model rate values or targets are interpreted in this stage.
Invoke only after protocol and source acquisition implementation are committed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from forecast_v596.acquire import external, need

MODEL_COMMIT = "fa789f0a32041532b89a8c2005befd90153cc6ca"
MODEL_RELEASE = "v0.4.0"
MODEL_RELEASE_UTC = "2021-03-24T22:04:12Z"
GEAR1_NAME = "GEAR1_downsampled.dat"
GCMT_NAME = "jan76_dec20.ndk"
SPECS = {
    GEAR1_NAME: {
        "url": "https://raw.githubusercontent.com/cseptesting/pycsep/" + MODEL_COMMIT +
               "/csep/artifacts/ExampleForecasts/GriddedForecasts/GEAR1_downsampled.dat",
        "bytes": 33438150,
        "git_blob_sha1": "3bd977f036bf44bcea90fc86fa162aa019cd366f",
    },
    GCMT_NAME: {
        "url": "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/jan76_dec20.ndk",
        "bytes": 23016960,
        "last_modified": "Fri, 30 Jul 2021 14:01:52 GMT",
        "etag": '"15f3600-5c857a95ccb24"',
    },
}
HEADERS = {"User-Agent": "CSEP research metadata audit/1.0", "Accept-Encoding": "identity"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def hash_stream(name, payload, out=None):
    """Bounded streaming hashes, including Git blob identity where available."""
    need(name in SPECS, "unknown source file")
    spec = SPECS[name]
    n = spec["bytes"]
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {n}\0".encode("ascii"))
    total = 0
    while True:
        chunk = payload.read(min(1 << 20, n-total+1))
        if not chunk:
            break
        total += len(chunk)
        need(total <= n, "source exceeds pinned byte length")
        sha.update(chunk)
        blob.update(chunk)
        if out is not None:
            out.write(chunk)
    need(total == n, "source byte length mismatch")
    if spec.get("git_blob_sha1") is not None:
        need(blob.hexdigest() == spec["git_blob_sha1"], "pinned Git blob mismatch")
    return {"bytes": total, "sha256": sha.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def verify_file(path, expected=None):
    path = external(path)
    need(path.name in SPECS and path.is_file() and not path.is_symlink(), "unexpected source file")
    with path.open("rb") as src:
        result = hash_stream(path.name, src)
    if expected is not None:
        need(all(expected.get(k) == result[k] for k in result), "frozen source digest mismatch")
    return result


def check_headers(name, r):
    spec = SPECS[name]
    need(r.status == 200 and r.geturl() == spec["url"], "unexpected source response or redirect")
    h = r.headers
    need(h.get("Content-Encoding") in (None, "identity"), "unexpected content encoding")
    length = h.get("Content-Length")
    if name == GCMT_NAME:
        need(length == str(spec["bytes"]), "GCMT content length header mismatch")
        need(h.get("Last-Modified") == spec["last_modified"], "GCMT Last-Modified mismatch")
        need(h.get("ETag") == spec["etag"], "GCMT ETag mismatch")
    else:
        # An immutable Git blob authenticates the full payload independently of
        # the transport's optional length header.
        need(length in (None, str(spec["bytes"])), "GEAR1 content length mismatch")


def acquire(cache, out, opener=None):
    cache = external(cache)
    out = external(out)
    need(cache != out and cache not in out.parents, "receipt inside cache prohibited")
    need(not cache.exists() and not out.exists(), "fresh cache and receipt required")
    cache.mkdir(mode=0o700)
    opener = opener or urllib.request.build_opener(NoRedirect())
    rows = []
    result = {
        "status": "blocked", "stage": "source_only_hash",
        "model_release": MODEL_RELEASE, "model_release_utc": MODEL_RELEASE_UTC,
        "model_commit": MODEL_COMMIT, "rate_values_read": False,
        "calibration_values_read": False, "target_values_read": False,
        "assessment_score": None, "records": rows,
        "gcmt_provenance_limit": "2021 HTTP validators and fixed byte length do not authenticate original publication bytes cryptographically; frozen current SHA256 only.",
    }
    try:
        for name, spec in SPECS.items():
            row = {"file": name, "url": spec["url"]}
            rows.append(row)
            part = cache / (name + ".part")
            try:
                req = urllib.request.Request(spec["url"], headers=HEADERS, method="GET")
                with opener.open(req, timeout=120) as r:
                    row.update({"http_status": r.status, "final_url": r.geturl(),
                                "content_length": r.headers.get("Content-Length"),
                                "content_encoding": r.headers.get("Content-Encoding"),
                                "last_modified": r.headers.get("Last-Modified"),
                                "etag": r.headers.get("ETag")})
                    check_headers(name, r)
                    with part.open("xb") as dst:
                        row.update(hash_stream(name, r, dst))
                    part.chmod(0o600)
                    part.rename(cache / name)
                row["status"] = "ok"
            except Exception as e:
                part.unlink(missing_ok=True)
                row.update(status="failed", error_type=type(e).__name__, error=str(e)[:250])
                raise
        result.update(status="acquisition_complete", stage="await_source_ledger_commit")
    except Exception as e:
        result.update(error_type=type(e).__name__, error=str(e)[:250])
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    r = acquire(args.cache, args.out)
    print(r["status"], r["stage"], r.get("error"))
    return 0 if r["status"] == "acquisition_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
