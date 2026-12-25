"""GEFE V22.02 source archive acquisition and central directory only."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

URLS = (
    "https://zenodo.org/records/6305669/files/gefe-quadtree-main.zip?download=1",
    "https://zenodo.org/api/records/6305669/files/gefe-quadtree-main.zip/content",
)
EXPECTED_MD5 = "1b1f59e08b0e347a23190b0fa45fc693"
MAX_BYTES = 60_000_000
MIN_BYTES = 1_000_000


def validated_inventory(path, expected_md5=EXPECTED_MD5, min_bytes=MIN_BYTES,
                        max_bytes=MAX_BYTES):
    size = path.stat().st_size
    if not min_bytes < size <= max_bytes:
        raise ValueError("archive byte count outside limits")
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as infile:
        while chunk := infile.read(1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != expected_md5:
        raise ValueError("archive MD5 mismatch")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        # Reading or checking CRC of members is prohibited by protocol.
        # Reject duplicates and potentially unsafe names even though not extracted.
        if len(names) != len(set(names)) or any(
            n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/")
            for n in names
        ):
            raise ValueError("unsafe or duplicate ZIP central member path")
    return {"bytes": size, "md5": md5.hexdigest(), "sha256": sha.hexdigest(),
            "member_names": names, "member_count": len(names)}


def acquisition(cache):
    cache = cache.resolve()
    if Path(__file__).resolve().parents[1] in (cache, *cache.parents):
        raise ValueError("cache must be external to research checkout")
    if any((p / ".git").exists() for p in (cache, *cache.parents)):
        raise ValueError("cache has Git ancestry")
    cache.mkdir(exist_ok=False, parents=True)
    out = {"source": "10.5281/zenodo.6305669", "attempts": [],
           "assessment_score": None, "members_opened": False,
           "forecast_values_parsed": False, "target_values_parsed": False}
    target = cache / "gefe-quadtree-main.zip"
    for url in URLS:
        try:
            result = subprocess.run(
                ["curl", "--disable", "-sS", "--no-location", "--max-time", "180", "--connect-timeout", "15",
                 "--max-filesize", str(MAX_BYTES), "--max-redirs", "0",
                 "--output", str(target), "--write-out", "%{http_code}", url],
                capture_output=True, text=True, timeout=185,
            )
            attempt = {"url": url, "curl_exit": result.returncode,
                       "http_status": result.stdout.strip(),
                       "received_bytes": target.stat().st_size if target.exists() else 0,
                       "stderr": result.stderr[:400]}
        except (subprocess.TimeoutExpired, OSError) as e:
            attempt = {"url": url, "error_type": type(e).__name__,
                       "received_bytes": target.stat().st_size if target.exists() else 0}
        out["attempts"].append(attempt)
        if attempt.get("curl_exit") == 0 and attempt.get("http_status") == "200":
            try:
                out["archive"] = validated_inventory(target)
                out["status"] = "archive_hash_verified_central_directory_only"
                return out
            except (ValueError, OSError, zipfile.BadZipFile) as e:
                attempt["validation_error"] = str(e)
        if target.exists():
            target.unlink()
    out["status"] = "blocked_exact_2022_archive_retrieval"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve()
    if output.exists() or root in (output, *output.parents):
        parser.error("use a fresh external output path")
    out = acquisition(args.cache)
    output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
