"""Audit mismatched V5.101 frozen target receipts; never calculate likelihoods."""
import argparse
import json
from pathlib import Path

from forecast_v596 import score
from forecast_v5100 import acquire,targets,verify
from forecast_v5101 import prepare,run

SOURCE_SHA = "07c9e57d8d9aed9ea2dd39eef056331d992da9aa5d4d72a00f2b145969bde1ea"
FORECAST_SHA = "e520be716be2e9bf63ea2b54b0bb8ea87cb9b902c1f7a06ff4f1859b199e48ac"
TARGET_SHA = "f107d1f093bb1d3b9d2e00a394d1c5b77d2ad54133fae683f93b123e0f5721ba"


def receipt_gate(cache,source,forecast,receipt):
    """Hash all ledgers and old target bytes; no event interpretation."""
    score.need(score.digest(source)==SOURCE_SHA and score.digest(forecast)==FORECAST_SHA
               and score.digest(receipt)==TARGET_SHA,"V5.101 ledger identity mismatch")
    f=run.load(forecast); x=run.load(receipt)
    score.need(f.get("status")=="forecast_gate_passed" and f.get("source_ledger_sha256")==SOURCE_SHA
               and f.get("target_values_read") is False and f.get("assessment_score") is None,
               "forecast gate not passed")
    score.need(x.get("status")=="acquisition_complete" and x.get("target_values_parsed") is False
               and x.get("assessment_score") is None and x.get("source_ledger_sha256")==SOURCE_SHA
               and x.get("forecast_ledger_sha256")==FORECAST_SHA,"target receipt gate not passed")
    records=x.get("records",[])
    score.need(len(records)==2 and {r["file"] for r in records}==set(targets.SOURCES),"target receipt inventory")
    for r in records:
        p=cache/r["file"]
        score.need(r.get("status")=="ok" and r.get("http_status")==200 and r.get("url")==targets.SOURCES[r["file"]]
                   and p.is_file() and not p.is_symlink() and p.stat().st_size==r.get("bytes")
                   and score.digest(p)==r.get("sha256"),"mismatched frozen target bytes")
    return f


def aggregate(wfs,fdsn,cells):
    """Strict independently parsed memberships, reduced to counts only."""
    left,_=verify._inventory(wfs,cells)
    right,_=verify._inventory(fdsn,cells)
    common=left.keys() & right.keys()
    day_match=sum(left[i][0].time.date()==right[i][0].time.date() for i in common)
    bin_match=sum(left[i][1]==right[i][1] for i in common)
    both_match=sum(left[i][0].time.date()==right[i][0].time.date()
                   and left[i][1]==right[i][1] for i in common)
    return {"wfs_rows":len(wfs),"fdsn_rows":len(fdsn),
            "wfs_selected":len(left),"fdsn_selected":len(right),
            "common_selected_ids":len(common),
            "common_selected_ids_matching_utc_day":day_match,
            "common_selected_ids_matching_native_bin":bin_match,
            "common_selected_ids_matching_utc_day_and_native_bin":both_match,
            "exact_membership_concordance":left.keys()==right.keys() and both_match==len(common)}


def diagnose(cache,source,forecast,receipt):
    f=receipt_gate(cache,source,forecast,receipt)
    p,q,replayed=run.prepare_gate(cache,source)
    score.need(f==replayed,"V5.101 forecast fingerprint mismatch")
    cells=prepare.mask_from_rates(p)
    w=verify.parse_wfs(cache/"targets.csv")
    t=verify.parse_fdsn(cache/"targets.xml")
    return {"status":"complete","stage":"old_membership_diagnostic","assessment_score":None,
            "likelihood_evaluated":False,"target_records_emitted":False,"target_values_read":True,
            "source_ledger_sha256":SOURCE_SHA,"forecast_ledger_sha256":FORECAST_SHA,
            "old_target_ledger_sha256":TARGET_SHA,**aggregate(w,t,cells)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("cache","source_ledger","forecast_ledger","old_target_ledger","out"):
        p.add_argument(field,type=Path)
    a=p.parse_args(); cache=acquire.external(a.cache); out=acquire.external(a.out)
    score.need(not out.exists(),"fresh output required")
    try:
        result=diagnose(cache,a.source_ledger,a.forecast_ledger,a.old_target_ledger)
    except Exception as e:
        # Never serialize raw parser errors: they can include source values.
        result={"status":"blocked","stage":"old_membership_diagnostic","assessment_score":None,
                "likelihood_evaluated":False,"target_records_emitted":False,
                "error_type":type(e).__name__,"error":"frozen receipt, forecast or strict target parser gate failed"}
    run.write(out,result)
    print(result["status"])
    return int(result["status"]!="complete")

if __name__=="__main__":raise SystemExit(main())
