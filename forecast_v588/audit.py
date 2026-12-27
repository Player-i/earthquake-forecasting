"""Inspect a fully verified HDF5 member's object metadata only."""
import argparse
from collections import Counter
from datetime import date, timedelta
from hashlib import file_digest
import json
from pathlib import Path
import re

import h5py

from forecast_v579.acquire import MEMBER

ROOT = Path(__file__).resolve().parents[1]
FIRST = date(2016, 7, 1)
LAST = date(2018, 6, 30)
Q1 = date(2017, 1, 1)
Q2 = date(2017, 4, 1)
PAT = re.compile(r"(\d{1,2})_(\d{1,2})_(\d{4})")


def require(cond, message):
    if not cond:
        raise ValueError(message)


def verify_source(src, ledger):
    require(src == src.resolve() and ROOT not in src.parents and src.is_file()
            and all(not (p/".git").exists() for p in src.parents),
            "external immutable-source path required")
    doc = json.loads(ledger.read_text())
    require(doc.get("ok") is True and doc.get("stage") == "verified_member"
            and doc.get("member") == MEMBER.name
            and doc.get("compressed_bytes") == MEMBER.compressed_size
            and doc.get("hdf5_bytes") == MEMBER.size
            and doc.get("crc32") == f"{MEMBER.crc32:08x}"
            and re.fullmatch(r"[0-9a-f]{64}", doc.get("compressed_sha256", ""))
            and re.fullmatch(r"[0-9a-f]{64}", doc.get("hdf5_sha256", "")),
            "complete V5.85 verification ledger required")
    require(src.stat().st_size == MEMBER.size, "HDF5 size mismatch")
    with src.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    require(digest == doc["hdf5_sha256"], "HDF5 byte hash mismatch")
    return digest


def hard(group, key, typ):
    require(isinstance(group.get(key, getlink=True), h5py.HardLink),
            "non-hard HDF5 link")
    thing = group[key]
    require(isinstance(thing, typ), "unexpected HDF5 object hierarchy")
    return thing


def inspect_structure(file, first=FIRST, last=LAST, missing_expected=18):
    dates = {}
    shapes = Counter()
    dtypes = Counter()
    for y in file:
        year = hard(file, y, h5py.Group)
        for m in year:
            month = hard(year, m, h5py.Group)
            for key in month:
                item = hard(month, key, h5py.Dataset)
                ds = PAT.findall(key)
                require(len(ds)==1, "ambiguous date key")
                mon, day, yr = map(int, ds[0])
                d = date(yr, mon, day)
                require(first <= d <= last and d not in dates, "date coverage/duplicate")
                require(item.ndim == 2 and item.shape[1] == 10 and item.shape[0] > 0
                        and item.dtype.kind in "iuf", "unexpected native forecast shape/dtype")
                require(not item.is_virtual and not item.external, "external or virtual data")
                shapes[str(item.shape)] += 1
                dtypes[str(item.dtype)] += 1
                dates[d] = True
    expected = {first+timedelta(days=i) for i in range((last-first).days+1)}
    missing = sorted(expected-dates.keys())
    require(len(missing)==missing_expected, "documented missing-day coverage mismatch")
    return {"total_calendar_days":len(expected),"available_days":len(dates),
            "missing_days":[d.isoformat() for d in missing],
            "q1_2017_available_days":[d.isoformat() for d in sorted(dates) if Q1 <= d < Q2],
            "dataset_shape_counts":dict(shapes),"dataset_dtype_counts":dict(dtypes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("acquisition", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    out=a.out.resolve()
    require(not out.exists() and ROOT not in out.parents, "fresh external output required")
    doc={"stage":"source_verification","assessment_score":None,"dataset_values_read":False}
    try:
        doc["hdf5_sha256"]=verify_source(a.source,a.acquisition)
        doc["stage"]="metadata_only_hdf5"
        with h5py.File(a.source,"r") as f:
            doc.update(inspect_structure(f))
        doc["status"]="metadata_contract_passed"
    except Exception as e:
        doc.update(status="blocked",error_type=type(e).__name__,error=str(e))
    out.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print(doc["status"])
    return 0 if doc["status"]=="metadata_contract_passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
