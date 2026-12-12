"""Check the published files against the checksum lists written when the tests were frozen.

The lists record files exactly as they were run. For publication, machine-specific paths in some
scripts were replaced by REPO_ROOT / QUAKE_WORKDIR (nothing else was edited), so those scripts are
reported as "differs"; everything else that is included should "match". Files that were kept only in
the work folder (models, catalogues, the benchmark's own repository) are reported as "not included".

Usage: python tools/verify_hashes.py
"""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (checksum list, folder its paths are relative to)
LISTS = [
    ("results/forecast_v4_frozen_hashes.txt", ""),
    ("results/npp_code_hashes_before_fixes.txt", "forecast_v4/npp"),
    ("results/npp_frozen_hashes.txt", ""),
    ("results/earthquakenpp/round3_new_code_hashes.txt", ""),
]
# frozen artifacts that were copied out of the work folder into this repository
MOVED = {"<workdir>/.cache/forecast_v4/v4/final/": "results/frozen/forecast_v4/"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    totals = {}
    for lst, base in LISTS:
        print(f"\n{lst}")
        for line in open(os.path.join(ROOT, lst), encoding="utf-8"):
            parts = line.split()
            if len(parts) != 2 or len(parts[0]) != 64 or line.startswith("#"):
                continue
            digest, path = parts
            for old, new in MOVED.items():
                if path.startswith(old):
                    path = new + path[len(old):]
            local = os.path.join(ROOT, base, path)
            if path.startswith("<") or not os.path.isfile(local):
                status = "not included"
            elif sha256(local) == digest:
                status = "match"
            else:
                status = "differs"
            totals[status] = totals.get(status, 0) + 1
            print(f"  {status:13s} {os.path.join(base, path) if base else path}")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(totals.items())))


if __name__ == "__main__":
    main()
