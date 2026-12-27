"""Independent Decimal likelihood/paired-bootstrap verification; shared input gates only.

Invoke on real sources only after the source, forecast and target ledgers are
committed, and after the primary score artifact exists. No individual target
reports, native rates or per-day scores are emitted.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal as D, localcontext
import hashlib, json, math, random
from pathlib import Path

START, END = date(2026,7,1),date(2026,11,1)
CAL_START, CAL_END = date(2014,1,1),date(2022,1,1)
NDAYS=(END-START).days
NCAL=(CAL_END-CAL_START).days
SEED=596
NBOOT=10000
BASES=("PPE","SUP")
ARMS=BASES+("mixture",)


def need(condition,message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _factorial_term(n):
    return D(math.factorial(n)).ln()


def _arm_probabilities(raw, wanted):
    """Normalize in Decimal; retain only observed exact and spatial bins."""
    total=D(0)
    observed={}
    spatial=defaultdict(D)
    needed_cells={k[:2] for k in wanted}
    for k,v in raw.items():
        v=D(str(v))
        need(v.is_finite() and v>=0,"invalid rate")
        total+=v
        if k in wanted:
            observed[k]=v
        if k[:2] in needed_cells:
            spatial[k[:2]]+=v
    need(total>0,"nonpositive mass")
    need(observed.keys()==wanted,"uncovered target")
    need(all(v>0 for v in observed.values()),"nonpositive target probability")
    return ({k:v/total for k,v in observed.items()},
            {cell:v/total for cell,v in spatial.items()})


def _gain(delta,n):
    return math.exp(float(delta/n)) if n else None


def _interval(values):
    if not values:
        return None
    values.sort()
    i=len(values)-1
    return [values[i//40],values[(39*i+39)//40]]


def _comparisons(base,mix,rows):
    """Direct per-report ratios cancel exposure and factorial terms."""
    bp,bs=base
    mp,ms=mix
    dn=[]
    for c in rows:
        n=sum(c.values())
        j=sum((D(v)*(mp[k]/bp[k]).ln() for k,v in c.items()),D(0))
        sp=sum((D(v)*(ms[k[:2]]/bs[k[:2]]).ln() for k,v in c.items()),D(0))
        dn.append((n,j,sp,j-sp))
    totals=[sum(r[i] for r in dn) for i in range(4)]
    n,jtotal,sptotal,mtotal=totals
    blocks=[]
    for a in range(0,NDAYS,7):
        segment=dn[a:a+7]
        blocks.append((len(segment),sum(v[0] for v in segment),sum((v[1] for v in segment),D(0))))
    require_blocks=17*[7]+[4]
    need([b[0] for b in blocks]==require_blocks,"block geometry")
    RNG=random.Random(SEED)
    per_report,per_day=[],[]
    zero=0
    for _ in range(NBOOT):
        w=Counter(RNG.randrange(len(blocks)) for _ in blocks)
        n_days=sum(w[i]*blocks[i][0] for i in w)
        count=sum(w[i]*blocks[i][1] for i in w)
        gain=sum((w[i]*blocks[i][2] for i in w),D(0))
        per_day.append(_gain(gain,n_days))
        if count:
            per_report.append(_gain(gain,count))
        else:
            zero+=1
    loo=[_gain(jtotal-b[2],n-b[1]) for b in blocks if n>b[1]]
    return {"reports":n,"joint_delta_nats":float(jtotal),"count_delta_nats":0.,
            "spatial_delta_nats":float(sptotal),"conditional_magnitude_delta_nats":float(mtotal),
            "per_report_gain":_gain(jtotal,n),"per_report_paired_95":_interval(per_report),
            "per_day_gain":_gain(jtotal,NDAYS),"per_day_paired_95":_interval(per_day),
            "active_day_delta_nats":float(sum((r[1] for r in dn if r[0]),D(0))),
            "quiet_day_delta_nats":float(sum((r[1] for r in dn if not r[0]),D(0))),
            "zero_report_draws":zero,"weekly_blocks":len(blocks),
            "leave_one_week_out_per_report":[min(loo),max(loo)] if loo else None}


def _absolutes(probabilities,rows,lam):
    """Integrated Poisson scores with exact factorial and separate spatial pooling."""
    p,s=probabilities
    nobs=sum(sum(c.values()) for c in rows)
    common=-D(NDAYS)*lam+D(nobs)*lam.ln()
    joint=common
    spatial=common
    count=common
    for c in rows:
        joint+=sum((D(n)*p[k].ln()-_factorial_term(n) for k,n in c.items()),D(0))
        aggregate=Counter()
        for k,n in c.items():
            aggregate[k[:2]]+=n
        spatial+=sum((D(n)*s[k].ln()-_factorial_term(n) for k,n in aggregate.items()),D(0))
        count-=_factorial_term(sum(c.values()))
    return {"joint":float(joint),"count":float(count),"spatial":float(spatial),
            "conditional_magnitude":float(joint-spatial)}


def independent_calculate(p,q,rows,ncal):
    need(ncal>0 and len(rows)==NDAYS and p.keys()==q.keys(),"matched fixed support")
    need(all(type(n) is int and n>0 for row in rows for n in row.values()),"nonpositive/nonintegral count")
    wanted={k for row in rows for k in row}
    with localcontext() as ctx:
        ctx.prec=40
        probs={"PPE":_arm_probabilities(p,wanted),"SUP":_arm_probabilities(q,wanted)}
        probs["mixture"]=tuple({k:(a[k]+b[k])/2 for k in a}
                               for a,b in zip(probs["PPE"],probs["SUP"]))
        lam=D(ncal)/NCAL
        ab={name:_absolutes(probs[name],rows,lam) for name in ARMS}
        cmp={name:_comparisons(probs[name],probs["mixture"],rows) for name in BASES}
        def good(x):
            return x["reports"]>0 and x["per_report_gain"]>1 and x["per_report_paired_95"][0]>1 and x["active_day_delta_nats"]>0
        return {"calibration_reports":ncal,"calibration_days":NCAL,"assessment_days":NDAYS,
                "active_days":sum(bool(r) for r in rows),"reports":sum(sum(r.values()) for r in rows),
                "expected_count_all_arms":float(lam*NDAYS),"absolute_scores":ab,"mixture_vs":cmp,
                "advancement_gate":all(good(x) for x in cmp.values()),
                "diagnostic_1_30_point_gate":all(x["reports"]>0 and x["per_report_gain"]>=1.30 for x in cmp.values()),
                "diagnostic_1_30_gate":all(good(x) and x["per_report_paired_95"][0]>=1.30 for x in cmp.values())}


def compare(a,b,label="aggregate"):
    """Every expected leaf is checked; no event data printed on mismatch."""
    if isinstance(a,dict):
        need(isinstance(b,dict) and a.keys()==b.keys(),label+" keys")
        for k,v in a.items():compare(v,b[k],label+"."+k)
    elif isinstance(a,list):
        need(isinstance(b,list) and len(a)==len(b),label+" lengths")
        for i,(v,w) in enumerate(zip(a,b)):compare(v,w,label+"["+str(i)+"]")
    elif isinstance(a,bool) or a is None or isinstance(a,int):
        need(type(b) is type(a) and a==b,label+" exact value")
    elif isinstance(a,float):
        need(type(b) in (float,int) and math.isclose(a,b,rel_tol=2e-11,abs_tol=2e-9),label+" arithmetic")
    else:
        need(a==b,label+" value")


def verify(cache,source,forecast,target,primary):
    # Share only frozen acquisition, geometry and cross-encoded identity gates;
    # no call to primary score.calculate or score_day or paired here.
    from forecast_v598 import run,prepare
    from forecast_v596 import acquire
    cache=acquire.external(cache)
    outcome=json.loads(primary.read_bytes())
    need(outcome["status"]=="complete" and outcome["target_identity_and_native_bin_concordance"] is True
         and outcome["forecast_ledger_sha256"]==digest(forecast)
         and outcome["target_ledger_sha256"]==digest(target),"primary provenance gate")
    p,q,fg=run.prepare_gate(cache,source)
    compare(fg,json.loads(forecast.read_bytes()),"forecast gate")
    days=run.verified_targets(cache,target,forecast,source,prepare.mask_from_rates(p))
    expected=independent_calculate(p,q,days,fg["calibration_reports"])
    compare(expected,outcome["assessment_score"])
    return {"status":"independent_score_match","primary_sha256":digest(primary),
            "all_aggregate_fields_reproduced":True,"shared_input_gates_replayed":True,
            "target_records_emitted":False,"bootstrap_draws_per_comparison":NBOOT}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","source","forecast","target","primary"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.cache,a.source,a.forecast,a.target,a.primary),sort_keys=True))
