"""Frozen Italy CSEP static-forecast transfer. No target acquisition without lock."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from hashlib import sha1, sha256
import json
import math
from pathlib import Path
import random
import urllib.request
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
BASE="https://raw.githubusercontent.com/cseptesting/italy2010_experiment/c452c25862b56cf99a9e2688d1ec6914f72ddbaf/"
MASK="https://raw.githubusercontent.com/cseptesting/pycsep/bd727aa37c3260431445bf7d98fbc2a96a8b1cd1/csep/artifacts/Regions/forecast.italy.M5.xml"
ARTIFACTS={
    "forecast.xml":(BASE+"models/chan.HZA_TI.italy.10yr.2010-01-01.xml",16312154,"ffd3828bf97ad4e215a4a088582b223f81ead798"),
    "mask.xml":(MASK,11887599,"c326bb71ec113bd8e03e6fca530e35770db5bda4"),
    "catalog.json":(BASE+"src/total/catalog.json",4014,"2194be01687337e44225ccdea8412cc915d0051c"),
}
NS={"f":"http://www.scec.org/xml-ns/csep/forecast/0.1"}
D=Decimal
CENTER_MAGS=tuple(range(50,91))
C=.95
YEARS=tuple(range(2010,2020))

def require(condition, message):
    if not condition: raise ValueError(message)
def blob_hash(data): return sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def fetch(cache,name):
    url,size,digest=ARTIFACTS[name]
    path=cache/name
    if path.exists(): data=path.read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"CSEP-research-replay/1.0"}),timeout=60) as r:
            require(r.status==200,"HTTP status")
            data=r.read(size+1)
    require(len(data)==size and blob_hash(data)==digest,"byte/blob mismatch: "+name)
    if not path.exists(): path.write_bytes(data)
    return data,{"source":url,"bytes":len(data),"git_blob_sha1":digest,"sha256":sha256(data).hexdigest(),"status":"verified"}
def center_key(cell):
    lo=(D(cell.attrib["lon"])-D(".05"))*10
    la=(D(cell.attrib["lat"])-D(".05"))*10
    require(lo==lo.to_integral_value() and la==la.to_integral_value(),"nonlattice midpoint")
    return int(lo),int(la)
def point_key(lon,lat):
    return tuple(int((D(str(v))*10).to_integral_value(rounding=ROUND_FLOOR)) for v in (lon,lat))
def mag_key(mag):
    # Lower edge 4.95; greatest center open as stored XML.
    return min(90,int((D(str(mag))*10+D(".5")).to_integral_value(rounding=ROUND_FLOOR)))
def read_xml(data,forecast=True):
    root=ET.fromstring(data); f=root.find("f:forecastData",NS)
    require(f is not None,"forecastData missing")
    layer=f.find("f:depthLayer",NS); dim=f.find("f:defaultCellDimension",NS)
    require(layer is not None and dim is not None,"mask metadata")
    require(D(dim.attrib["latRange"])==D(".1")==D(dim.attrib["lonRange"]),"cell spacing")
    if forecast:
        require(D(layer.attrib["min"])==0 and D(layer.attrib["max"])==30,"forecast depth")
        for k,v in {"modelName":"HZA_TI","version":"1.0","author":"Chan","issueDate":"2009-11-27T15:00:00Z","forecastStartDate":"2010-01-01T00:00:00Z","forecastEndDate":"2020-01-01T00:00:00Z","defaultMagBinDimension":"0.1","lastMagBinOpen":"1"}.items():
            require(f.findtext("f:"+k,None,NS)==v,"forecast header "+k)
    cells={}
    for cell in layer.findall("f:cell",NS):
        key=center_key(cell)
        require(key not in cells,"duplicate midpoint")
        if forecast:
            bins=cell.findall("f:bin",NS)
            mags=tuple(int(D(b.attrib["m"])*10) for b in bins)
            require(mags==CENTER_MAGS and all(D(b.attrib["m"])*10==m for b,m in zip(bins,mags)),"magnitude lattice")
            require(all(b.attrib.get("mk","1")=="1" for b in bins),"unexpected mask flag")
            rates=tuple(float(b.text) for b in bins)
            require(all(math.isfinite(x) and x>=0 for x in rates),"invalid rate")
            cells[key]=rates
        else: cells[key]=None
    require(len(cells)==8993,"canonical cell count")
    return cells
def read_catalog(data,cells):
    j=json.loads(data,parse_float=D)
    rows=j["catalog"]
    require(isinstance(rows,list),"catalog schema")
    seen=set(); counts={y:Counter() for y in YEARS}
    for row in rows:
        require(isinstance(row,list) and len(row)==6,"catalog row shape")
        ident,millis,lat,lon,depth,mag=row
        require(isinstance(ident,str) and ident and isinstance(millis,int) and ident not in seen,"catalog identity")
        seen.add(ident)
        require(all(D(str(x)).is_finite() for x in (lat,lon,depth,mag)),"nonfinite catalog")
        yr=datetime.fromtimestamp(millis/1000,tz=timezone.utc).year
        require(yr in YEARS and D("4.95")<=mag and 0<=depth<30,"catalog outside or ambiguous reporting bounds")
        key=point_key(lon,lat); require(key in cells,"catalog outside canonical mask")
        counts[yr][(key,mag_key(mag))]+=1
    return counts
def poisson(n,rate):
    if rate==0: return -math.inf if n else 0.
    return -rate+n*math.log(rate)-math.lgamma(n+1)
def quantile(v,p):
    if not v: return None
    v=sorted(v);i=(len(v)-1)*p;k=int(i)
    return v[k] if i==k else v[k]*(1-i+k)+v[k+1]*(i-k)
def gain(delta,n):
    return math.exp(delta/n) if n else None
def report(cells,counts):
    total=math.fsum(x for v in cells.values() for x in v)
    require(total>0,"nonpositive total rate")
    lam=total/10
    ns=[sum(counts[y].values()) for y in YEARS]
    ds=[n*math.log(C)+(1-C)*lam for n in ns]
    nn=sum(ns);dd=math.fsum(ds)
    b0=poisson(nn,total);b1=poisson(nn,C*total)
    require(math.isclose(dd,b1-b0,abs_tol=1e-10),"integrated difference invariant")
    joint_ok=True;j0=j1=0.
    for y in YEARS:
        for (key,m),n in counts[y].items():
            rate=cells[key][m-50]/10
            if rate==0: joint_ok=False;continue
            j0+=n*math.log(rate)-math.lgamma(n+1)
            j1+=n*math.log(C*rate)-math.lgamma(n+1)
    if joint_ok:
        j0-=total;j1-=C*total
        require(math.isclose(j1-j0,dd,abs_tol=1e-8),"joint difference invariant")
    blocks=[(ns[i]+ns[i+1],ds[i]+ds[i+1]) for i in range(0,10,2)]
    rng=random.Random(580);event=[];year=[];zeros=0
    for _ in range(10000):
        bb=[blocks[rng.randrange(5)] for _ in blocks]
        n=sum(x[0] for x in bb);d=math.fsum(x[1] for x in bb)
        year.append(gain(d,10))
        if n:event.append(gain(d,n))
        else:zeros+=1
    pi=[quantile(event,p) for p in (.025,.975)]
    yi=[quantile(year,p) for p in (.025,.975)]
    geo_lambda={}
    geo_counts=Counter()
    for (lo,la),rates in cells.items():
        k=(lo//20,la//20)
        geo_lambda.setdefault(k,[]).append(math.fsum(rates))
    for y in YEARS:
        for ((lo,la),m),n in counts[y].items():
            geo_counts[(lo//20,la//20)]+=n
    geo_blocks=[(geo_counts[k],geo_counts[k]*math.log(C)+(1-C)*math.fsum(geo_lambda[k])) for k in sorted(geo_lambda)]
    require(math.isclose(math.fsum(d for _,d in geo_blocks),dd,abs_tol=1e-9),"geographic blocks invariant")
    gdraws=[];gzero=0;rng=random.Random(580)
    for _ in range(10000):
        bb=[geo_blocks[rng.randrange(len(geo_blocks))] for _ in geo_blocks]
        n=sum(x[0] for x in bb);d=math.fsum(x[1] for x in bb)
        if n:gdraws.append(gain(d,n))
        else:gzero+=1
    gi=[quantile(gdraws,p) for p in (.025,.975)]
    loo=[gain(dd-d,nn-n) for n,d in blocks if nn-n]
    active=math.fsum(d for n,d in zip(ns,ds) if n)
    quiet=math.fsum(d for n,d in zip(ns,ds) if not n)
    ge=gain(dd,nn);gy=gain(dd,10)
    success=bool(ge and ge>1 and gy>1 and pi[0] is not None and pi[0]>1 and gi[0] is not None and gi[0]>1 and yi[0]>1 and active>=0)
    intervals=[{"start":2010+i,"end_exclusive":2015+i,"reports":sum(ns[i:i+5]),"delta_nats":sum(ds[i:i+5]),"gain_per_report":gain(sum(ds[i:i+5]),sum(ns[i:i+5]))} for i in (0,5)]
    return {"report_count":nn,"expected_baseline":total,"expected_candidate":C*total,
            "count_ll_baseline":b0,"count_ll_candidate":b1,"delta_nats":dd,"gain_per_report":ge,
            "gain_per_year":gy,"paired_95_per_report":pi,"paired_95_per_year":yi,
            "zero_report_bootstrap_draws":zeros,"geo_blocks":len(geo_blocks),"geo_paired_95_per_report":gi,"geo_zero_report_draws":gzero,"leave_block_out_gain_range":[min(loo),max(loo)] if loo else None,
            "active_year_delta_nats":active,"quiet_year_delta_nats":quiet,
            "joint_ll_baseline":j0 if joint_ok else None,"joint_ll_candidate":j1 if joint_ok else None,
            "joint_support":joint_ok,"conditional_spatial_magnitude_delta":0 if joint_ok else None,
            "subperiods":intervals,"promising_gate":success,"diagnostic_1_30_gate":bool(success and pi[0]>=1.3 and gi[0]>=1.3)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",required=True,type=Path);p.add_argument("--protocol-lock",required=True);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();require(len(a.protocol_lock)==40 and all(x in "0123456789abcdef" for x in a.protocol_lock),"exact protocol commit SHA required");cache=a.cache.resolve()
    require(cache!=ROOT and ROOT not in cache.parents,"cache must be outside source worktree");cache.mkdir(parents=True,exist_ok=True)
    out={"protocol_commit":a.protocol_lock,"inputs":{}}
    try:
        raw,m=fetch(cache,"forecast.xml");out["inputs"]["forecast.xml"]=m;cells=read_xml(raw)
        raw,m=fetch(cache,"mask.xml");out["inputs"]["mask.xml"]=m;mask=read_xml(raw,False)
        require(cells.keys()==mask.keys(),"canonical mask disagreement")
        raw,m=fetch(cache,"catalog.json");out["inputs"]["catalog.json"]=m
        counts=read_catalog(raw,cells)
        out["result"]=report(cells,counts);out["status"]="completed"
    except Exception as e:out["status"]="blocked";out["blocker_type"]=type(e).__name__;out["blocker"]=str(e)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["status"])
    if out["status"]!="completed":raise SystemExit(1)
if __name__=="__main__":main()
