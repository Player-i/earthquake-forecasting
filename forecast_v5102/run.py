"""Replay locked source, prepare forecasts, then independently matched target score."""
import argparse, json, math
from collections import Counter
from pathlib import Path
from forecast_v596 import score
from forecast_v5100 import acquire,verify
from forecast_v5102 import targets
from forecast_v5101 import prepare
from forecast_v5101.sensitivity import sensitivity

def load(p):
    return json.loads(p.read_bytes())
def write(p,x):
    with p.open("x") as f:json.dump(x,f,indent=2,allow_nan=False,sort_keys=True);f.write("\n")
def source_gate(cache,ledger):
    a=load(ledger)
    score.need(a.get("status")=="acquisition_complete" and a.get("rate_values_read") is False
               and a.get("target_values_read") is False and a.get("calibration_values_read") is False,"source ledger gate")
    good=[r for r in a["records"] if r.get("status")=="ok"]
    score.need(len(good)==len(acquire.SPECS) and {r["file"] for r in good}==set(acquire.SPECS),"source inventory")
    for r in good:
        path=cache/r["file"]
        score.need(path.is_file() and not path.is_symlink(),"missing source file or symlink")
        score.need(r["url"] in acquire.paths(r["file"]),"unexpected source request URL")
        actual=acquire.verify_file(path)
        score.need(all(r[k]==v for k,v in actual.items()),"source hash changed")
    return prepare.prepare(cache)

def prediction_fingerprint(p,q,n,metadata):
    from hashlib import sha256
    from struct import pack
    pn=score.normalize(p);qn=score.normalize(q);m=score.mixture(pn,qn)
    hashes={}
    for k,v in (("PPE",pn),("SUP",qn),("mixture",m)):
        h=sha256()
        for key,rate in sorted(v.items()):
            h.update(pack(">iiid",*key,rate))
        hashes[k]=h.hexdigest()
    return {"source_geometry":metadata,"calibration_reports":n,
            "calibration_days":(score.CAL_END-score.CAL_START).days,
            "expected_count_all_arms":n/(score.CAL_END-score.CAL_START).days*score.NDAYS,
            "normalized_bin_probability_fingerprints":hashes}

def prepare_gate(cache,ledger):
    p,q,n,m=source_gate(cache,ledger)
    score.need(n>0 and p.keys()==q.keys(),"source support/cal count")
    return p,q,{"status":"forecast_gate_passed","source_ledger_sha256":score.digest(ledger),
                "target_values_read":False,"assessment_score":None,**prediction_fingerprint(p,q,n,m)}

def event_inventory(events,active):
    found={};duplicate=set()
    for ident,t,lon,lat,depth,mag,typ in events:
        score.need(ident and ident not in duplicate,"duplicate/empty target ID")
        duplicate.add(ident)
        score.need(typ.strip().lower() not in ("","unknown","nan","null","none","na"),"missing/unknown target event type")
        if typ.strip().lower()!="earthquake":continue
        if not score.START<=t.date()<score.END:continue
        key=prepare.event_key(lon,lat,depth,mag,active)
        if key is not None:
            found[ident]=((t.date()-score.START).days,key)
    return found

def verified_targets(cache,ledger,fg,source,active):
    prior=Path(__file__).resolve().parents[1]/"results/v5.101/targets.json"
    score.need(score.digest(prior)=="f107d1f093bb1d3b9d2e00a394d1c5b77d2ad54133fae683f93b123e0f5721ba","original target ledger changed")
    score.need(score.digest(fg)=="e520be716be2e9bf63ea2b54b0bb8ea87cb9b902c1f7a06ff4f1859b199e48ac","original forecast lock changed")
    old=load(prior)
    x=load(ledger)
    score.need(x.get("prior_target_ledger_sha256")==score.digest(prior),"original target receipt not referenced")
    expected_fdsn=next(r for r in old["records"] if r["file"]=="targets.xml")
    score.need([r for r in x["records"] if r["file"]=="targets.xml"]==[expected_fdsn],"original FDSN receipt not preserved")
    score.need(x.get("status")=="acquisition_complete" and x.get("target_values_parsed") is False and
               x.get("forecast_ledger_sha256")==score.digest(fg) and x.get("source_ledger_sha256")==score.digest(source),"target ledger gate")
    records=x["records"]
    score.need(len(records)==2 and {r["file"] for r in records}==set(targets.SOURCES),"target inventory")
    for r in records:
        p=cache/r["file"]
        score.need(r["status"]=="ok" and r["url"]==targets.SOURCES[r["file"]] and p.is_file() and not p.is_symlink()
                   and p.stat().st_size==r["bytes"] and score.digest(p)==r["sha256"],"target bytes changed")
    w=event_inventory(score.wfs_events(cache/"targets.csv"),active)
    f=event_inventory(score.fdsn_events(cache/"targets.xml"),active)
    score.need(w==f,"WFS/FDSN event ID/day/native-bin mismatch")
    days=[Counter() for _ in range(score.NDAYS)]
    for d,key in w.values():days[d][key]+=1
    return days

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("score",))
    for name in ("cache","source_ledger","out"):parser.add_argument(name,type=Path)
    parser.add_argument("--forecast-ledger",type=Path);parser.add_argument("--target-ledger",type=Path)
    a=parser.parse_args();cache=acquire.external(a.cache);out=acquire.external(a.out)
    score.need(not out.exists(),"fresh ledger required")
    report={"status":"blocked","stage":"source_geometry_and_calibration","assessment_score":None,"target_values_read":False}
    try:
        p,q,fg=prepare_gate(cache,a.source_ledger)
        if a.mode=="prepare":report=fg
        else:
            score.need(a.forecast_ledger is not None and a.target_ledger is not None,"all committed ledgers required")
            score.need(load(a.forecast_ledger)==fg,"forecast fingerprint replay mismatch")
            report.update(stage="target_identity_membership",target_values_read=True)
            days=verified_targets(cache,a.target_ledger,a.forecast_ledger,a.source_ledger,prepare.mask_from_rates(p))
            report.update(stage="integrated_score")
            independent_days,identity_diagnostic=verify.independent_membership(cache/"targets.csv",cache/"targets.xml",prepare.mask_from_rates(p))
            score.need(days==independent_days,"independent target membership differs")
            result=score.calculate(p,q,days,fg["calibration_reports"])
            independent=verify.independent_calculate(p,q,independent_days,fg["calibration_reports"])
            verify.compare(independent,result)
            sensitivity_result=sensitivity(p,q,days,fg["calibration_reports"],fg["source_geometry"]["unknown_type_diagnostic"],result)
            report.update(status="complete",assessment_score=result,
                          forecast_ledger_sha256=score.digest(a.forecast_ledger),target_ledger_sha256=score.digest(a.target_ledger),
                          target_identity_and_native_bin_concordance=True,independent_score_arithmetic=True,
                          independent_identity_diagnostic=identity_diagnostic, count_sensitivity=sensitivity_result,
                          prior_target_ledger_sha256=score.digest(Path(__file__).resolve().parents[1]/"results/v5.101/targets.json"))
    except Exception as e:report.update(error_type=type(e).__name__,error=str(e)[:300])
    write(out,report);print(report["status"],report.get("stage"),report.get("error"))
    return 0 if report["status"]!="blocked" else 1
if __name__=="__main__":raise SystemExit(main())
