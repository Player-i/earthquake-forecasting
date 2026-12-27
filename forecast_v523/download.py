"""Fetch paired published USGS products to an external research cache.

The CSV contains content hashes only. Verify them against ComCat metadata
before use. Use a new empty cache for an independent retrieval.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

KINDS = ("forecast", "forecast_data")
FIELDS = ("vid", "forecast_sha256", "forecast_data_sha256", "forecast_error", "forecast_data_error")
BASE = "https://earthquake.usgs.gov/product/oaf"


def valid_product(path, kind):
    data = path.read_bytes()
    obj = json.loads(data)
    required = "forecast" if kind == "forecast" else "mainshock"
    if not isinstance(obj, dict) or required not in obj:
        raise ValueError("Incorrect product")
    return hashlib.sha256(data).hexdigest()


def fetch(row, kind, cache):
    code, source, update = (row[k] for k in ("code", "source", "update_time"))
    folder = cache / update
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / (kind + ".json")
    if dst.exists():
        try:
            return valid_product(dst, kind), ""
        except ValueError:
            return "", "invalid_cache"
    url = f"{BASE}/{code}/{source}/{update}/{kind}.json"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        p = subprocess.run(
            ["curl", "--disable", "--proto", "=https", "-fsSL",
             "--connect-timeout", "10", "--max-time", "30", "--retry", "2",
             "--retry-max-time", "45", "-o", str(path), "-w", "%{http_code}", url],
            capture_output=True, text=True, timeout=85,
        )
        if p.returncode or p.stdout != "200":
            return "", f"http_{p.stdout.strip()}_curl_{p.returncode}"
        digest = valid_product(path, kind)
        path.replace(dst)
        return digest, ""
    except subprocess.TimeoutExpired:
        return "", "timeout"
    except ValueError:
        return "", "invalid_product"
    finally:
        path.unlink(missing_ok=True)


def download(cohort, cache, output):
    with cohort.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(set(r["vid"] for r in rows)) != len(rows):
        raise ValueError("Need distinct product IDs")
    if len(set(r["update_time"] for r in rows)) != len(rows):
        raise ValueError("Cache requires unique update timestamps")
    for row in rows:
        if (not all(re.fullmatch(r"[a-zA-Z0-9_-]+", row[k]) for k in ("source", "code"))
                or not re.fullmatch(r"[0-9]{13}", row["update_time"])):
            raise ValueError("Invalid product URL components")
    manifests = [{"vid": r["vid"]} for r in rows]
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {pool.submit(fetch, r, k, cache): (i, k) for i, r in enumerate(rows) for k in KINDS}
        for j, future in enumerate(as_completed(tasks), 1):
            i, kind = tasks[future]
            digest, error = future.result()
            manifests[i][kind + "_sha256"] = digest
            manifests[i][kind + "_error"] = error
            if j % 20 == 0 or j == len(tasks):
                print(f"Checked {j} of {len(tasks)} files", flush=True)
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifests)
    good = sum(all(r[k + "_sha256"] for k in KINDS) for r in manifests)
    print(f"Retrieved {good} of {len(rows)} product pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    download(args.cohort, args.cache, args.output)
