"""Freeze new original-archive calendar from prior metadata only."""
import argparse, hashlib, json
from datetime import date,timedelta
from pathlib import Path
PIN="a230f70491d534ce019b27bc1cbaa118233a3aec74736c2e17f98f55c2736118"
SOURCE="b5bb4ba8a0abb8919be21ddeb0dbc9acb70ed33c03302ddb0b9c084a093e07fd"
START=date(2017,4,1); END=date(2018,7,1)
def cohort(b):
    if hashlib.sha256(b).hexdigest()!=PIN: raise ValueError("metadata hash drift")
    m=json.loads(b)
    if not (m["status"]=="metadata_contract_passed" and m["hdf5_sha256"]==SOURCE and m["dataset_values_read"] is False):
        raise ValueError("metadata gate")
    missing=set(map(date.fromisoformat,m["missing_days"]))
    dates=[START+timedelta(days=i) for i in range((END-START).days)]
    available=[d.isoformat() for d in dates if d not in missing]
    return {"status":"calendar_checkpoint_only","start":START.isoformat(),"end_exclusive":END.isoformat(),
            "calendar_days":len(dates),"available_days":len(available),
            "missing_days":[d.isoformat() for d in dates if d in missing],
            "available_dates":available,"v588_sha256":PIN,"source_sha256":SOURCE,
            "authenticated_issue_receipts":0,"issue_time_eligibility":"not_yet_investigated",
            "verification_catalog_provenance":"not_yet_investigated","eligible_for_issuance_scoring":0,
            "rate_values_read":False,"target_values_read":False,"assessment_score":None}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("metadata",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    q=cohort(a.metadata.read_bytes())
    with a.output.open("x") as f:json.dump(q,f,indent=2);f.write("\n")
