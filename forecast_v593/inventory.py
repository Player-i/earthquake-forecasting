"""Exact source central-directory metadata only; no forecast or catalog bodies."""
import argparse, json, re
from pathlib import Path
from forecast_v579 import acquire as old
from forecast_v581.acquire import CurlSource
from forecast_v592.cohort import cohort

ROOT=Path(__file__).resolve().parents[1]
def classify(name):
    n=name.lower()
    if re.search(r'(receipt|submission|provenance|manifest|timestamp|logfile|history|version|\.meta(?:$|/)|(?:^|/)logs?(?:$|/))',n):
        return "receipt_like_name"
    if re.search(r'(catalog|observations?|verification|observed)',n):
        return "catalog_like_name"
    if n.endswith((".hdf5",".h5",".dat")):
        return "forecast_like_name"
    return "other"

def inventory(tail):
    old.require(len(tail)==old.TAIL_SIZE and old.sha256(tail)==old.TAIL_SHA256,"pinned ZIP tail mismatch")
    members,bounds=old.parse_directory(tail,old.ARCHIVE_SIZE)
    old.require(members.get(old.MEMBER.name)==old.MEMBER,"exact model identity mismatch")
    rows=[{"name":n,"compressed_bytes":m.compressed_size,"raw_bytes":m.size,
           "crc32":f"{m.crc32:08x}","filename_category":classify(n)} for n,m in sorted(members.items())]
    counts={k:sum(row["filename_category"]==k for row in rows) for k in
        ("receipt_like_name","catalog_like_name","forecast_like_name","other")}
    return {"directory_bounds":list(bounds),"member_count":len(rows),"members":rows,"filename_counts":counts,
            "receipt_evidence_authenticated":False,"catalog_provenance_authenticated":False}

def run(src,cohort_meta):
    c=cohort(cohort_meta)
    x={"status":"blocked","source":old.URL,"v592_available_days":c["available_days"],
        "eligible_for_issuance_score":0,"member_payloads_read":False,
        "target_values_read":False,"assessment_score":None}
    try:
        src.head()
        tail=src.read(old.ARCHIVE_SIZE-old.TAIL_SIZE,old.ARCHIVE_SIZE-1)
        result=inventory(tail)
        src.head()
        x.update(result,status="inventory_complete",tail_sha256=old.sha256(tail))
    except Exception as e:
        x.update(error_type=type(e).__name__,error=str(e)[:700])
    x.update(http_requests=src.requests,response_body_bytes=src.bytes_read)
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    old.require(a.output.resolve()==a.output and ROOT not in a.output.parents and not a.output.exists(),"fresh external output required")
    x=run(CurlSource(seconds=120,byte_limit=old.TAIL_SIZE+1),
          (ROOT/"results/v5.88/metadata.json").read_bytes())
    with a.output.open("x") as f:json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
    print(x["status"],x.get("member_count"),x.get("filename_counts"),x.get("error"))
    return 0 if x["status"]=="inventory_complete" else 1
if __name__=="__main__":raise SystemExit(main())
