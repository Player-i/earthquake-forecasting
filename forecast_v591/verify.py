"""Independent offline V5.91 replay, no primary-scorer imports or network.

Use only after both protocol and acquisition locks are committed. Read raw
external cache without printing or persisting individual events or bin rates.
"""
from argparse import ArgumentParser
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal as D, ROUND_FLOOR, localcontext
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import re
from xml.dom import minidom

import h5py
import numpy as np

START = date(2017,1,1)
START_MS = int(datetime(2017,1,1,tzinfo=timezone.utc).timestamp()*1000)
C = D("0.95")
SHAPE = (391782,10)
RAW_HASH = "b5bb4ba8a0abb8919be21ddeb0dbc9acb70ed33c03302ddb0b9c084a093e07fd"
RAW_SIZE = 975242565
TEMPLATE_HASH = "174606ce96cbb2f13a85fdecba5e1545fd71c99927e51de912fc7ad1e33f2937"
PINNED = {"template.xml":(10171636,TEMPLATE_HASH),
          "grid.json":(113450,"37fa4cdeb70667f67fb63a88aecffcea324796f924ec9f39632a482c6104cf22"),
          "config.yml":(944,"6363846bb94e602253ed1e8f5a98d73acb6352579f911225e55c4f48fceba392"),
          "original_catalog.json":(740453,"1dbc7d66bb3a56088b4d941f812436cc76ba62531c3e85d73c557cf69485c6bf"),
          "viewer_catalog.json":(None,None)}
VIEW = "https://raw.githubusercontent.com/pabloitu/csep-experiments/3a95491cceede8cf214fca5bb2dc48c780daece9/california-td/"
ORIG = "https://raw.githubusercontent.com/pabloitu/csep-experiments/6577c3c99505da0151da766608d37c01baeece57/california-td/"
URLS = {"template.xml":"https://raw.githubusercontent.com/cseptesting/pycsep/bd727aa37c3260431445bf7d98fbc2a96a8b1cd1/csep/artifacts/Regions/csep-forecast-template-M5.xml",
        "grid.json":VIEW+"grid.json","config.yml":ORIG+"config.yml",
        "original_catalog.json":ORIG+"catalog.json","viewer_catalog.json":VIEW+"catalog.json"}

def need(x,label):
    if not x: raise ValueError(label)

def digest(p):
    with p.open("rb") as f: return file_digest(f,"sha256").hexdigest()

def doc(p):
    return json.loads(p.read_bytes(),parse_float=D)

def integral(v):
    need(v == v.to_integral_value(),"grid template not on lattice")
    return int(v)

def mask_from_template(cache):
    tree=minidom.parse(str(cache/"template.xml"))
    layer,=tree.getElementsByTagNameNS("*","depthLayer")
    size,=tree.getElementsByTagNameNS("*","defaultCellDimension")
    need((D(layer.getAttribute("min")),D(layer.getAttribute("max")))==(0,30),"template depth")
    need(tuple(D(size.getAttribute(k)) for k in ("lonRange","latRange"))==(D(".1"),)*2,"template cells")
    xy=[tuple(integral((D(node.getAttribute(k))-D(".05"))*10) for k in ("lon","lat"))
        for node in layer.getElementsByTagNameNS("*","cell")]
    grid=doc(cache/"grid.json")
    gxy=[tuple(integral(x*10) for x in pair) for pair in grid["origins"]]
    need(grid["dh"]==D(".1") and len(xy)==len(set(xy))==len(gxy)==7682 and set(xy)==set(gxy),"mask mismatch")
    return sorted(xy)

def bin_at(lat,lon,depth,mag,mask):
    lat,lon,depth,mag=map(D,(lat,lon,depth,mag))
    need(all(v.is_finite() for v in (lat,lon,depth,mag)),"nonfinite target")
    if not (D("3.95")<=mag and 0<=depth<30): return None
    xx,yy=lon*10,lat*10
    x,y=(int(v.to_integral_value(rounding=ROUND_FLOOR)) for v in (xx,yy))
    neighbors=[]
    for a,b in ((xx,x),(yy,y)):
        near=a.to_integral_value()
        neighbors.append([int(near)-1,int(near)] if a!=near and abs(a-near)<D("1e-9") else [b])
    need(len({(a,b) in mask for a in neighbors[0] for b in neighbors[1]})==1,"ambiguous target mask edge")
    if (x,y) not in mask:return None
    m=min(50,int(((mag-D("3.95"))*10).to_integral_value(rounding=ROUND_FLOOR)))
    return x,y,m

def recount(cache,xy):
    mask=set(xy)
    def day(t):
        need(type(t)==int,"invalid origin time")
        return (t-START_MS)//86400000
    orig=doc(cache/"original_catalog.json")["catalog"]
    seen=set(); expected={}
    for ident,t,lat,lon,dep,mag in orig:
        need(isinstance(ident,str) and ident and (ident,t) not in seen,"duplicate original id/time")
        seen.add((ident,t))
        i=day(t);b=bin_at(lat,lon,dep,mag,mask)
        if i in range(90) and b is not None:
            need(D(mag)<D("9.05"),"viewer finite-bound support not established")
            need(1000 <= t%86400000 < 86399000,"ambiguous UTC outer-second event")
            expected[(ident,t)]=(i,b)
    vv=doc(cache/"viewer_catalog.json")["testing"]
    need(all(vv["filters"].get(k)==v for k,v in {"region":"california_relm_region","mag_min":D("3.95"),
          "mag_max":D("8.95"),"depth_min":0,"depth_max":30}.items()),"viewer filters")
    fields=("id","t","lat","lon","depth","mag","w")
    need(all(len(vv[k])==vv["n"] for k in fields),"viewer cardinality")
    displayed={}
    for ident,t,lat,lon,dep,mag,w in zip(*(vv[k] for k in fields)):
        i=day(t);b=bin_at(lat,lon,dep,mag,mask)
        need(isinstance(ident,str) and ident and (ident,t) not in displayed and i in range(90)
             and w==[i] and b is not None and 1000 <= t%86400000 < 86399000,"viewer membership")
        displayed[(ident,t)]=(i,b)
    need(displayed==expected,"source/viewer report-bin membership mismatch")
    return {i:Counter(b for d,b in expected.values() if d==i) for i in range(90)}

def native_sorted(ds,expected):
    a=np.array(ds,dtype=np.float64)
    need(a.shape[1]==10 and np.isfinite(a).all(),"native row format")
    # Compare full native geometry to reconstructed physical edges, using integer
    # triples only as keys; independently sort lexically rather than packed codes.
    xyz=np.column_stack((np.around(a[:,0]*10),np.around(a[:,2]*10),np.around((a[:,6]-3.95)*10))).astype(np.int64)
    x,y,z=xyz.T
    lows=np.column_stack((x/10,y/10,3.95+z/10))
    physical=np.column_stack((lows[:,0],lows[:,0]+.1,lows[:,1],lows[:,1]+.1,
                              np.zeros(len(a)),np.full(len(a),30.),lows[:,2],np.where(z==50,10.0,lows[:,2]+.1)))
    need(np.all(np.abs(a[:,:8]-physical)<=2e-5),"native edges/depth/width")
    need(np.all((x>=-1800)&(x<1800)&(y>=-900)&(y<900)&(z>=0)&(z<51)),"native bounds")
    need(np.all(a[:,8]>=0) and np.isin(a[:,9],[0,1]).all(),"native rates or flags")
    s=np.lexsort((z,y,x));ordered=xyz[s]
    need(len(ordered)<2 or not np.any(np.all(ordered[1:]==ordered[:-1],axis=1)),"native duplicates")
    active=s[a[s,9]==1]
    need(np.array_equal(xyz[active],expected),"native active rows differ from canonical template")
    return a[active,8]

def read_days(source,metadata):
    with h5py.File(source,"r") as f:
        selected={};all_dates=set()
        def hard(g,k,t):
            need(isinstance(g.get(k,getlink=True),h5py.HardLink),"non-hard link")
            v=g[k];need(isinstance(v,t),"unexpected archive hierarchy")
            return v
        for y in f:
            yy=hard(f,y,h5py.Group)
            for m in yy:
                mm=hard(yy,m,h5py.Group)
                for name in mm:
                    ds=hard(mm,name,h5py.Dataset)
                    match=re.findall(r"(\d{1,2})_(\d{1,2})_(\d{4})",name)
                    need(len(match)==1,"ambiguous date")
                    mon,day,y=map(int,match[0]);d=date(y,mon,day)
                    need(d not in all_dates and date(2016,7,1)<=d<=date(2018,6,30)
                         and ds.shape==SHAPE and str(ds.dtype)=="float32"
                         and not ds.is_virtual and not ds.external,"native metadata drift")
                    all_dates.add(d);i=(d-START).days
                    if 0<=i<90:selected[i]=ds
        need(len(all_dates)==712 and sorted(d.isoformat() for d in all_dates if date(2017,1,1)<=d<date(2017,4,1))
             ==metadata["q1_2017_available_days"],"V5.88 native dates drift")
        yield selected

def ll(rates, counts, lookup):
    n=sum(counts.values());lam=D.from_float(math.fsum(rates))
    cmp_lam=D.from_float(math.fsum(float(C)*rates))
    cfac=D.from_float(math.lgamma(n+1))
    cbase=-lam-cfac+(D(n)*lam.ln() if n else 0)
    cscaled=-cmp_lam-cfac+(D(n)*cmp_lam.ln() if n else 0)
    jb=-lam;jc=-cmp_lam
    for b,v in counts.items():
        rt=D.from_float(float(rates[lookup[b]]))
        need(rt>0 and v>0,"positive report outside rate support")
        fact=D.from_float(math.lgamma(v+1))
        jb+=v*rt.ln()-fact
        jc+=v*(rt*C).ln()-fact
    delta=D(n)*C.ln()+(1-C)*lam
    need(abs((jc-jb)-delta)<D("1e-8") and abs((cscaled-cbase)-delta)<D("1e-8"),"independent integrated delta disagrees")
    return n,lam,delta,cbase,cscaled,jb,jc

def summarize(rows):
    def block(inds):
        rr=[rows[i] for i in inds]
        return (len(rr),sum(r[0] for r in rr),sum((r[2] for r in rr),D(0)))
    weeks=[block(i for i in rows if i//7==w) for w in range(13)]
    k,n,z=block(rows)
    lam=sum((r[1] for r in rows.values()),D(0))
    active=block(i for i in rows if rows[i][0]);quiet=block(i for i in rows if not rows[i][0])
    rng=random.Random(589);dper=[];nper=[];zero_d=zero_r=0
    for _ in range(10000):
        w=Counter(rng.randrange(13) for _ in range(13))
        d,r,s=(sum(weeks[j][i]*cnt for j,cnt in w.items()) for i in range(3))
        if d:dper.append(s/d)
        else:zero_d+=1
        if r:nper.append(s/r)
        else:zero_r+=1
    def pct(a,p,low):
        x=sorted(a);ix=D(p)*(len(x)-1)
        return x[math.floor(ix) if low else math.ceil(ix)] if x else None
    def metric(den,vals):
        return {"gain":(z/den).exp(),"paired_low":pct(vals,".025",True).exp() if vals else None,
                "paired_high":pct(vals,".975",False).exp() if vals else None} if den else None
    dmetric,rmetric=metric(k,dper),metric(n,nper)
    loo=[((z-dz)/(n-dn)).exp() for _,dn,dz in weeks if n>dn]
    promising=bool(rmetric and all(x["gain"]>1 and x["paired_low"] is not None and x["paired_low"]>1
                                 for x in (dmetric,rmetric)) and active[2]>=0)
    return {"available_days":k,"reports":n,"active_days":active[0],"quiet_days":quiet[0],
      "delta_nats":z,"active_delta_nats":active[2],"quiet_delta_nats":quiet[2],
      "expected_count_issued":lam,"expected_count_scaled":C*lam,
      **{s:sum((r[j] for r in rows.values()),D(0)) for j,s in enumerate(
          ("count_baseline","count_candidate","joint_baseline","joint_candidate"),3)},
      "per_report":rmetric,"per_day":dmetric,"bootstrap_zero_day_draws":zero_d,
      "bootstrap_zero_report_draws":zero_r,
      "outcome_free_ceiling_per_day":((1-C)*lam/k).exp(),
      "outcome_free_ceiling_per_report_if_positive":(C.ln()+(1-C)*lam).exp(),
      "leave_one_week_out_per_report":[min(loo),max(loo)] if loo else None,
      "identity_ablation_delta_nats":0.0,"conditional_spatial_magnitude_gain_nats":0.0,
      "promising":promising,"diagnostic_gate_1_30":bool(promising and rmetric["paired_low"]>=D("1.30"))}

def compare(a,b):
    if isinstance(a,dict):
        need(isinstance(b,dict) and set(a)==set(b),"summary field mismatch")
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        need(isinstance(b,list) and len(a)==len(b),"list mismatch")
        for u,v in zip(a,b):compare(u,v)
    elif isinstance(a,(float,D)):
        need(math.isclose(float(a),float(b),rel_tol=2e-11,abs_tol=2e-10),"numeric mismatch")
    else:need(a==b,"summary mismatch")

def verify(source,acq,meta,cache,access,summary):
    a,m,l,s=map(doc,(acq,meta,access,summary))
    need(a["ok"] and a["hdf5_sha256"]==m["hdf5_sha256"]==l["hdf5_sha256"]==RAW_HASH
         and source.stat().st_size==RAW_SIZE and digest(source)==RAW_HASH
         and m["status"]=="metadata_contract_passed" and not m["dataset_values_read"]
         and l["status"]=="acquisition_complete" and not l["target_values_parsed"]
         and l["v585_ledger_sha256"]==digest(acq) and l["v588_ledger_sha256"]==digest(meta)
         and l["v590_ledger_sha256"]=="f0d25828eca775767aa09bded46be37d9f5e0d6d0f06b4ae304595cd4ce85555"
         and s["status"]=="complete" and s["access_ledger_sha256"]==digest(access),"acquisition gates/digests")
    records=l["records"];need(len(records)==len(PINNED) and {r["file"] for r in records}==set(PINNED),"file inventory")
    for r in records:
        name=r["file"];p=cache/name;n,h=PINNED[name]
        need(r["status"]=="ok" and r["source"]==URLS[name] and p.is_file() and not p.is_symlink()
             and p.stat().st_size==r["bytes"] and digest(p)==r["sha256"]
             and (n is None or n==r["bytes"]) and (h is None or h==r["sha256"]),"source input digest mismatch")
    xy=mask_from_template(cache);triples=[(x,y,j) for x,y in xy for j in range(51)]
    exp=np.array(triples);lookup={key:j for j,key in enumerate(triples)}
    counts=recount(cache,xy)
    with localcontext() as ctx:
        ctx.prec=40;rows={}
        for ds in read_days(source,m):
            need(sorted(ds)==l["q1_available_days"] and l["validated_days"]==len(ds),"selected cohort mismatch")
            for i in sorted(ds):rows[i]=ll(native_sorted(ds[i][:],exp),counts[i],lookup)
        expected=summarize(rows)
    compare(expected,s["assessment_score"])
    print("Independent offline replay passed: exact raw/artifact digests; DOM template and lexical native bin mask; "
          "90-day source/viewer report-bin membership; Decimal full integrated score and 10000 weighted weekly draws. "
          "No individual records or native rates emitted.")

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("source","acq","meta","cache","access","summary"):p.add_argument(k,type=Path)
    a=p.parse_args()
    verify(a.source,a.acq,a.meta,a.cache,a.access,a.summary)
