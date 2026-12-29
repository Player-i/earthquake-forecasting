"""Frozen V5.113 synthetic-only falsification; aggregate output, no raw data."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import numpy as np
from forecast_v5113 import issuance as i

CAL=32
ASSESS=64
DAY=86400
HORIZON=7*DAY
SCENARIOS=("stationary", "mid_assessment_change", "alternating_two_issues", "equal_mixture_truth")
DRAWS=2000
BLOCK=8


def bank():
    result=np.full((6,6),.09)
    np.fill_diagonal(result,.55)
    return result*np.array([4.,6.,3.,8.,5.,7.])[:,None]


def truth(name, index, rates):
    if name=="stationary":
        return rates[0]
    if name=="mid_assessment_change":
        return rates[0 if index<CAL+ASSESS//2 else 3]
    if name=="alternating_two_issues":
        return rates[0 if (index//2)%2==0 else 3]
    if name=="equal_mixture_truth":
        return rates.mean(axis=0)
    raise ValueError("unfrozen scenario")


def interval(delta, reports, indices):
    d=np.asarray(delta).reshape(-1,BLOCK).sum(axis=1)
    n=np.asarray(reports).reshape(-1,BLOCK).sum(axis=1)
    rd=d[indices].sum(axis=1)
    rn=n[indices].sum(axis=1)
    valid=rn>0
    return {"gain_per_report_95":list(map(float,np.exp(np.quantile(rd[valid]/rn[valid],[.025,.975])))) if valid.any() else None,
            "undefined_draws":int((~valid).sum())}


def contrast(delta,reports,indices):
    total=float(np.sum(delta))
    n=int(np.sum(reports))
    return {"delta_nats":total,"gain_per_report":math.exp(total/n) if n else None,
            **interval(delta,reports,indices)}


def run_scenario(name,index):
    rng_cal,rng_assess=[np.random.default_rng(s) for s in np.random.SeedSequence(5113+index).spawn(2)]
    rates=bank()
    cells=tuple("invented_cell_"+str(j) for j in range(6))
    history=[]
    reports=[]
    scores=[]
    totals=Counter()
    maxerr=0.
    for k in range(CAL+ASSESS):
        t=k*HORIZON
        f=i.Forecast(t,t,t+HORIZON,t-1,cells,rates)
        pred=i.forecast(f,history)
        rng=rng_cal if k<CAL else rng_assess
        y=rng.poisson(truth(name,k,rates))
        release=f.end+(2 if k%2==0 else 21)*DAY
        history.append(i.Closed(f,release,y))
        if k<CAL:
            continue
        r={"equal":pred["equal"],"candidate":pred["candidate"],"count_matched":pred["count_matched"]}
        r.update({arm:rates[j] for j,arm in enumerate(i.ARMS)})
        ll={key:float(i.integrated_ll(v,y)) for key,v in r.items()}
        maxerr=max(maxerr,max(abs(ll[key]-i.independent_ll(v,y)) for key,v in r.items()))
        reports.append(int(y.sum()))
        scores.append(ll)
        for key in r:
            totals[key]+=float(r[key].sum())
    need=len(scores)==ASSESS and maxerr<1e-10
    if not need:
        raise ValueError("synthetic independent arithmetic verification failed")
    arr={key:np.array([x[key] for x in scores]) for key in scores[0]}
    rng=np.random.default_rng(15113+index)
    indices=rng.integers(ASSESS//BLOCK,size=(DRAWS,ASSESS//BLOCK))
    best=max(i.ARMS,key=lambda a:arr[a].sum())
    return {"scenario":name,"calibration_issues":CAL,"assessment_issues":ASSESS,
            "reports":sum(reports),"expected_counts":{k:float(v) for k,v in totals.items()},
            "total_log_likelihood_nats":{k:float(v.sum()) for k,v in arr.items()},
            "candidate_vs_equal":contrast(arr["candidate"]-arr["equal"],reports,indices),
            "count_matched_vs_equal":contrast(arr["count_matched"]-arr["equal"],reports,indices),
            "candidate_vs_strongest_individual_descriptive":{
                "arm":best,**contrast(arr["candidate"]-arr[best],reports,indices)},
            "max_independent_score_error":maxerr}


def run():
    return {"status":"synthetic_only_complete","actual_assessment_score":None,
            "real_catalog_values_read":False,"real_forecast_values_read":False,
            "scenarios":[run_scenario(s,j) for j,s in enumerate(SCENARIOS)],
            "limitation":"Invented arbitrary six-arm bank, independent synthetic Poisson counts. No actual V5 learned weights or earthquake forecasting performance measured. Best individual is selected descriptively on synthetic assessment, not a prechosen comparator."}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    path=args.output
    if path.exists(): raise ValueError("fresh aggregate output required")
    result=run()
    with path.open("x") as stream:
        json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
    print(result["status"])


if __name__=="__main__":
    main()
