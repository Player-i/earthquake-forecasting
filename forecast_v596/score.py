"""Frozen rate-normalized independent NZ static-shape mixture scoring."""
from collections import Counter
from datetime import date,timedelta,datetime,timezone
import csv, hashlib, json, math, random
from pathlib import Path
from decimal import Decimal as D, ROUND_FLOOR
import xml.etree.ElementTree as ET

START=date(2026,7,1); END=date(2026,11,1)
CAL_START=date(2014,1,1); CAL_END=date(2022,1,1)
NDAYS=(END-START).days
SEED=596; NBOOT=10000
ALPHA=.5
D0=D("0"); MMIN=D("4.95")
ROOT=Path(__file__).resolve().parents[1]

def need(x,msg):
    if not x:raise ValueError(msg)
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def normalize(x):
    need(all(math.isfinite(v) and v>=0 for v in x.values()),"invalid shape rates")
    s=math.fsum(x.values());need(s>0,"empty shape")
    return {k:v/s for k,v in x.items()}
def mixture(p,q):
    need(p.keys()==q.keys(),"support differs")
    return {k:ALPHA*p[k]+(1-ALPHA)*q[k] for k in p}
def marg(x):
    g={}
    for (lon,lat,m),v in x.items():g[(lon,lat)]=g.get((lon,lat),0.)+v
    return g
def score_day(p,c,lam,sp=None):
    n=sum(c.values())
    need(n>=0 and lam>0 and math.isfinite(lam),"invalid count exposure")
    need(all(k in p and p[k]>0 and v>0 for k,v in c.items()),"target outside positive common support")
    if sp is None:
        need(abs(math.fsum(p.values())-1)<1e-10,"normalized mass mismatch")
        sp=marg(p)
    joint=-lam+math.fsum(v*math.log(lam*p[k])-math.lgamma(v+1) for k,v in c.items())
    count=-lam+n*math.log(lam)-math.lgamma(n+1)
    sp_counts=Counter()
    for (x,y,m),v in c.items():sp_counts[(x,y)]+=v
    spatial=-lam+math.fsum(v*math.log(lam*sp[k])-math.lgamma(v+1) for k,v in sp_counts.items())
    return {"n":n,"joint":joint,"count":count,"spatial":spatial,"conditional_magnitude":joint-spatial}
def ratio(d,n):return math.exp(d/n) if n else None
def paired(rows):
    # rows (n, joint delta, count delta, spatial delta, conditional magnitude delta)
    need(len(rows)==NDAYS,"full fixed daily support required")
    blocks=[rows[i:i+7] for i in range(0,len(rows),7)]
    def summarize(r):return [sum(x[j] for x in r) for j in range(5)]
    weekly=[summarize(b) for b in blocks];total=summarize(rows)
    r=random.Random(SEED);event=[];day=[];z=0
    for _ in range(NBOOT):
        idx=[r.randrange(len(blocks)) for j in blocks]
        n=sum(weekly[j][0] for j in idx);delta=sum(weekly[j][1] for j in idx)
        day.append(ratio(delta,sum(len(blocks[j]) for j in idx)))
        if n:event.append(ratio(delta,n))
        else:z+=1
    def interval(vals):
        if not vals:return None
        vals=sorted(vals);return [vals[math.floor(.025*(len(vals)-1))],vals[math.ceil(.975*(len(vals)-1))]]
    loo=[ratio(total[1]-b[1],total[0]-b[0]) for b in weekly if total[0]>b[0]]
    active=sum(v[1] for v in rows if v[0]>0)
    quiet=sum(v[1] for v in rows if not v[0])
    return {"reports":total[0],"joint_delta_nats":total[1],"count_delta_nats":total[2],
            "spatial_delta_nats":total[3],"conditional_magnitude_delta_nats":total[4],
            "per_report_gain":ratio(total[1],total[0]),"per_report_paired_95":interval(event),
            "per_day_gain":ratio(total[1],len(rows)),"per_day_paired_95":interval(day),
            "active_day_delta_nats":active,"quiet_day_delta_nats":quiet,
            "zero_report_draws":z,"weekly_blocks":len(blocks),"leave_one_week_out_per_report":[min(loo),max(loo)] if loo else None}
def calculate(p,q,days,cal_count):
    need(cal_count>0 and len(days)==NDAYS,"calibration/assessment contract")
    p=normalize(p);q=normalize(q);m=mixture(p,q)
    lam=cal_count/(CAL_END-CAL_START).days
    scores={}
    for name,shape in (("PPE",p),("SUP",q),("mixture",m)):
        need(abs(math.fsum(shape.values())-1)<1e-10,"normalized shape")
        spatial=marg(shape)
        scores[name]=[score_day(shape,c,lam,spatial) for c in days]
    cmp={}
    for k in ("PPE","SUP"):
        rr=[]
        for a,b in zip(scores["mixture"],scores[k]):
            need(a["n"]==b["n"],"matched targets")
            rr.append([a["n"]]+[a[j]-b[j] for j in ("joint","count","spatial","conditional_magnitude")])
        z=paired(rr)
        need(abs(z["count_delta_nats"])<1e-10 and abs(z["quiet_day_delta_nats"])<1e-10,"matched count/quiet ablation")
        cmp[k]=z
    def passed(r):return r["per_report_gain"] is not None and r["per_report_gain"]>1 and r["per_report_paired_95"][0]>1 and r["active_day_delta_nats"]>0
    return {"calibration_reports":cal_count,"calibration_days":(CAL_END-CAL_START).days,
            "assessment_days":NDAYS,"active_days":sum(bool(c) for c in days),
            "reports":sum(sum(c.values()) for c in days),"expected_count_all_arms":lam*NDAYS,
            "absolute_scores":{k:{j:math.fsum(r[j] for r in rr) for j in ("joint","count","spatial","conditional_magnitude")} for k,rr in scores.items()},
            "mixture_vs":cmp,"advancement_gate":all(passed(r) for r in cmp.values()),
            "diagnostic_1_30_point_gate":all(r["per_report_gain"] is not None and r["per_report_gain"]>=1.30 for r in cmp.values()),
            "diagnostic_1_30_gate":all(passed(r) and r["per_report_paired_95"][0]>=1.30 for r in cmp.values())}

def parse_time(s):
    t=datetime.fromisoformat(s.strip().replace("Z","+00:00"))
    if t.tzinfo is None:t=t.replace(tzinfo=timezone.utc)
    need(t.utcoffset()==timedelta(0),"non-UTC input timestamp")
    return t.astimezone(timezone.utc)

def wfs_events(p):
    with p.open(newline="",encoding="utf-8-sig") as f:
        d=csv.DictReader(f);need(d.fieldnames is not None and all(k in d.fieldnames for k in ("publicid","origintime","latitude","longitude","depth","magnitude","eventtype")),"WFS header mismatch")
        rows=list(d)
    need(len(rows)<20000,"WFS row cap reached")
    return [(r["publicid"],parse_time(r["origintime"]),D(r["longitude"]),D(r["latitude"]),D(r["depth"]),D(r["magnitude"]),r["eventtype"]) for r in rows]

def fdsn_events(p):
    root=ET.parse(p).getroot()
    def tag(x):return x.tag.rsplit("}",1)[-1]
    def child(x,n):return next((y for y in x if tag(y)==n),None)
    def txt(x,n):
        v=child(x,n);need(v is not None and v.text is not None,"missing XML field "+n);return v.text
    def val(x,n):
        v=child(x,n);need(v is not None,"missing XML "+n);return txt(v,"value")
    def ident(s):
        z=s.rsplit("/",1)[-1].rsplit("=",1)[-1]
        need(bool(z),"empty public ID");return z
    need(tag(root)=="quakeml","not QuakeML")
    ev=[]
    for e in root.iter():
        if tag(e)!="event":continue
        y=txt(e,"preferredOriginID");xm=txt(e,"preferredMagnitudeID")
        oo=[v for v in e if tag(v)=="origin" and v.get("publicID")==y]
        mm=[v for v in e if tag(v)=="magnitude" and v.get("publicID")==xm]
        need(len(oo)==len(mm)==1,"ambiguous XML preferred solution")
        o,mag=oo[0],mm[0]
        q=child(e,"type");typ=q.text if q is not None and q.text else "unknown"
        ev.append((ident(e.attrib["publicID"]),parse_time(val(o,"time")),D(val(o,"longitude")),D(val(o,"latitude")),D(val(o,"depth"))/1000,D(val(mag,"mag")),typ))
    need(len(ev)<20000,"FDSN row ceiling")
    return ev
