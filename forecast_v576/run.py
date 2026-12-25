"""V5.76 count-only CSEP archive replay; no result-file or quantized-map requests."""
from __future__ import annotations
import argparse
import concurrent.futures
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
VIEW_SHA = "3a95491cceede8cf214fca5bb2dc48c780daece9"
MAIN_SHA = "6577c3c99505da0151da766608d37c01baeece57"
CSEP_SHA = "bd727aa37c3260431445bf7d98fbc2a96a8b1cd1"
VIEW = "https://raw.githubusercontent.com/pabloitu/csep-experiments/" + VIEW_SHA + "/california-td/"
SOURCE = "https://raw.githubusercontent.com/pabloitu/csep-experiments/" + MAIN_SHA + "/california-td/"
TEMPLATE = "https://raw.githubusercontent.com/cseptesting/pycsep/" + CSEP_SHA + "/csep/artifacts/Regions/csep-forecast-template-M5.xml"
EXPORT = "https://raw.githubusercontent.com/cseptesting/floatcsep/1f5e52b7a5b589710431336152fba8613cea1c61/floatcsep/postprocess/web/export.py"
START = datetime(2017,1,1,tzinfo=timezone.utc)
MISSING = {0,1,2,7,20}
DAYS = tuple(i for i in range(90) if i not in MISSING)
MAGS = [round(3.95+i/10,2) for i in range(51)]
C = 0.95

def require(x, label):
    if not x:
        raise ValueError(label)

def stamp(day):
    return (START+timedelta(days=day)).isoformat().replace("+00:00","Z")

def expected_inputs(targets=True):
    files={"manifest.json":VIEW+"manifest.json","grid.json":VIEW+"grid.json","template.xml":TEMPLATE,
           "config.yml":SOURCE+"config.yml","models.yml":SOURCE+"models.yml","convert.py":SOURCE+"convert.py","export.py":EXPORT}
    files.update({f"header_{i}.json":VIEW+f"forecasts/m0_w{i}.json" for i in DAYS})
    if targets: files.update({"original_catalog.json":SOURCE+"catalog.json","viewer_catalog.json":VIEW+"catalog.json"})
    return files

def outside_cache(path):
    path=path.resolve()
    require(path!=ROOT and ROOT not in path.parents,"raw cache must be external")
    path.mkdir(parents=True,exist_ok=True)
    return path

def fetch(name,url,cache):
    path=cache/name
    try:
        if not path.exists():
            req=urllib.request.Request(url,headers={"User-Agent":"CSEP-research-replay/1.0"})
            with urllib.request.urlopen(req,timeout=25) as resp:
                require(resp.status==200,"HTTP status")
                data=resp.read()
            path.write_bytes(data)
        else: data=path.read_bytes()
        return {"file":name,"source":url,"status":"ok","bytes":len(data),"sha256":sha256(data).hexdigest()}
    except Exception as exc:
        return {"file":name,"source":url,"status":type(exc).__name__,"http_status":getattr(exc,"code",None)}

def get_json(cache,name): return json.loads((cache/name).read_bytes())

def validate_manifest(m):
    require(m["schema"]==1,"manifest schema")
    require(m["region"]["name"]=="california_relm_region","manifest region")
    for key,expected in {"dh":.1,"mag_min":3.95,"mag_max":8.95,"mag_bin":.1,"depth_min":0,"depth_max":30}.items():
        require(m["region"][key]==expected,"region "+key)
    require(m["magnitudes"]==MAGS,"manifest magnitude bins")
    ww=m["time_windows"]
    require(len(ww)==90,"window count")
    for i,w in enumerate(ww):
        require((w["id"],w["start"],w["end"])==(f"w{i}",stamp(i),stamp(i+1)),"manifest time")
    match=[x for x in m["models"] if x["id"]=="m0"]
    require(len(match)==1 and match[0]["name"]=="ETAS_DR","baseline identity")
    require(match[0]["forecasts"]=={f"w{i}":f"forecasts/m0_w{i}.json" for i in DAYS},"missing-day mask drift")

def grid_key(value):
    v=Decimal(str(value))*10
    require(v==v.to_integral_value(),"region origin off 0.1 deg lattice")
    return int(v)

def validate_grid(grid,template):
    require(grid["dh"]==.1,"grid spacing")
    origins=[(grid_key(x),grid_key(y)) for x,y in grid["origins"]]
    require(len(origins)==len(set(origins))==7682,"grid cardinality")
    ns={"f":"http://www.scec.org/xml-ns/csep/forecast/0.1"};xml=ET.fromstring(template)
    layer=xml.find(".//f:depthLayer",ns)
    require(float(layer.attrib["min"])==0 and float(layer.attrib["max"])==30,"template depth")
    cell=xml.find(".//f:defaultCellDimension",ns)
    require(float(cell.attrib["lonRange"])==.1 and float(cell.attrib["latRange"])==.1,"template grid spacing")
    canonical=[(grid_key(Decimal(x.attrib["lon"])-Decimal(".05")),grid_key(Decimal(x.attrib["lat"])-Decimal(".05"))) for x in layer.findall("f:cell",ns)]
    require(len(canonical)==len(set(canonical))==7682 and set(canonical)==set(origins),"RELM template mismatch")
    return set(origins)

def validate_header(h,i):
    require(h["model"]=="m0" and h["window"]==f"w{i}","header identity")
    require(h["mags"]==MAGS and h["n_cells"]==7682 and h["grid"]=="region","header region/bins")
    require(h["data"]==f"forecasts/m0_w{i}.bin","header schema")
    vals=h["totals"]
    require(len(vals)==51 and all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in vals),"totals")
    require(all(y<=x+1e-12 for x,y in zip(vals,vals[1:])),"cumulative ordering")
    require(all(abs(x-round(x,4))<=1e-12 for x in vals),"unexpected rate precision")
    require(math.isfinite(h["vmin"]) and math.isfinite(h["vmax"]) and h["vmax"]>=h["vmin"],"visual metadata")
    return float(vals[0])

def check_sources(cache):
    config=(cache/"config.yml").read_text();models=(cache/"models.yml").read_text()
    convert=(cache/"convert.py").read_text();exporter=(cache/"export.py").read_text()
    for marker in ("start_date: 2017-01-01T00:00:00","end_date: 2017-04-01T00:00:00","horizon: 1days",
                   "region: california_relm_region","mag_min: 3.95","mag_max: 8.95","depth_min: 0","depth_max: 30",
                   "catalog: catalog.json","pycsep_version: v0.8.2"):
        require(marker in config,"config source marker")
    require("- ETAS_DR:" in models and "forecast_unit: 1" in models,"model config marker")
    require("%.6e" in convert and "10.5281/zenodo.15076187" in convert,"archive conversion marker")
    require("totals = _round(np.cumsum(rates[:, ::-1], axis=1)[:, ::-1].sum(axis=0), 4)" in exporter and "dtype=np.uint8" in exporter,"exporter marker")
    validate_manifest(get_json(cache,"manifest.json"))
    grid=validate_grid(get_json(cache,"grid.json"),(cache/"template.xml").read_bytes())
    return grid,{i:validate_header(get_json(cache,f"header_{i}.json"),i) for i in DAYS}

def inside(lon,lat,grid):
    a,b=Decimal(str(lon))*10,Decimal(str(lat))*10
    key=(int(a.to_integral_value(rounding=ROUND_FLOOR)),int(b.to_integral_value(rounding=ROUND_FLOOR)))
    # Decimal arithmetic implements lower-inclusive edges exactly; if a
    # coordinate is merely very close to an outer edge, reject ambiguity.
    aa=int(a.to_integral_value());bb=int(b.to_integral_value())
    near_a=a!=aa and abs(a-aa)<Decimal("1e-9")
    near_b=b!=bb and abs(b-bb)<Decimal("1e-9")
    vals={(x,y) in grid for x in ([aa-1,aa] if near_a else [key[0]])
                       for y in ([bb-1,bb] if near_b else [key[1]])}
    require(len(vals)==1,"ambiguous near-lattice mask edge")
    return key in grid

def win(time):
    require(isinstance(time,int) and not isinstance(time,bool),"event milliseconds")
    return (time-int(START.timestamp()*1000))//86400000

def recount_original(cat,grid):
    matches={i:set() for i in range(90)};seen=set()
    require(isinstance(cat["catalog"],list),"CSEPCatalog JSON")
    for row in cat["catalog"]:
        require(len(row)==6,"CSEPCatalog dtype arity")
        ident,t,lat,lon,dep,mag=row
        require(isinstance(ident,str) and ident,"event identity")
        require(all(math.isfinite(float(x)) for x in [lat,lon,dep,mag]),"invalid event")
        require((ident,t) not in seen,"duplicate source event")
        seen.add((ident,t))
        i=win(t)
        if i in matches and 3.95<=mag<9.05 and 0<=dep<30 and inside(lon,lat,grid):
            matches[i].add((ident,t))
    return matches

def recount_membership(obj):
    test=obj["testing"];f=test["filters"]
    require(f["region"]=="california_relm_region" and f["mag_min"]==3.95 and f["mag_max"]==8.95 and f["depth_min"]==0 and f["depth_max"]==30,"testing filters")
    fields=("id","t","lat","lon","depth","mag","w")
    require(all(len(test[k])==test["n"] for k in fields),"testing columns")
    matches={i:set() for i in range(90)};seen=set()
    for ident,t,membership in zip(test["id"],test["t"],test["w"]):
        require(isinstance(ident,str) and ident and (ident,t) not in seen,"test identity")
        seen.add((ident,t));i=win(t)
        require(i in matches and membership==[i],"testing membership UTC mismatch")
        matches[i].add((ident,t))
    return matches

def rates_bounds(t):
    eps=5e-7
    return max(0.,t-.00005-1e-12)/(1+eps),(t+.00005+1e-12)/(1-eps)

def daily(n,t,c=C):
    lo,hi=rates_bounds(t)
    require(n==0 or lo>0,"positive day with unestablished baseline support")
    require(c in (C,1.),"no coefficient search")
    z=n*math.log(c)
    return z+(1-c)*lo,z+(1-c)*t,z+(1-c)*hi

def percentile(xs,q):
    require(len(xs)>0,"undefined interval")
    v=sorted(xs);k=math.floor(q*(len(v)-1)) if q<.5 else math.ceil(q*(len(v)-1))
    return v[k]

def summary(counts,totals):
    require(set(totals)==set(DAYS) and set(counts)==set(range(90)),"population drift")
    rows=[(i,counts[i],totals[i],*daily(counts[i],totals[i])) for i in DAYS]
    def block(rr):
        return (len(rr),sum(r[1] for r in rr),*(math.fsum(r[j] for r in rr) for j in (3,4,5)))
    blocks=[block([r for r in rows if k<=r[0]<k+7]) for k in range(0,90,7)]
    k,n,lo,pt,hi=block(rows);bootstrap=random.Random(576);dl,dh,nl,nh=[],[],[],[];zero=0
    for _ in range(10000):
        draw=[blocks[bootstrap.randrange(len(blocks))] for _ in blocks]
        dk,dn,dlo,dpt,dhi=(sum(b[j] for b in draw) for j in range(5))
        dl.append(dlo/dk);dh.append(dhi/dk)
        if dn: nl.append(dlo/dn);nh.append(dhi/dn)
        else: zero+=1
    active=block([r for r in rows if r[1]]);quiet=block([r for r in rows if not r[1]])
    loo=[math.exp((pt-b[3])/(n-b[1])) for b in blocks if n>b[1]]
    lamhi=math.fsum(rates_bounds(t)[1] for t in totals.values())
    per_event=None if not n else {"gain":math.exp(pt/n),"bound_low":math.exp(lo/n),"bound_high":math.exp(hi/n),
        "paired_low":math.exp(percentile(nl,.025)) if nl else None,"paired_high":math.exp(percentile(nh,.975)) if nh else None}
    per_day={"gain":math.exp(pt/k),"bound_low":math.exp(lo/k),"bound_high":math.exp(hi/k),
             "paired_low":math.exp(percentile(dl,.025)),"paired_high":math.exp(percentile(dh,.975))}
    promising=bool(per_event is not None and per_event["bound_low"]>1 and per_event["paired_low"] is not None and per_event["paired_low"]>1 and per_day["bound_low"]>1 and per_day["paired_low"]>1 and active[2]>=0)
    return {"available_days":k,"active_days":active[0],"reports":n,"expected_count_issued":math.fsum(totals.values()),
            "expected_count_scaled":C*math.fsum(totals.values()),"delta_nats_lower":lo,"delta_nats":pt,"delta_nats_upper":hi,
            "active_delta_lower":active[2],"active_delta_nats":active[3],"quiet_delta_lower":quiet[2],"quiet_delta_nats":quiet[3],
            "per_report":per_event,"per_day":per_day,"outcome_free_ceiling_per_day":math.exp((1-C)*lamhi/k),
            "outcome_free_ceiling_per_report_if_positive":math.exp(math.log(C)+(1-C)*lamhi),"n_bootstrap_zero_report":zero,
            "leave_one_week_out_per_report":None if not loo else [min(loo),max(loo)],"promising":promising,
            "gate_1_30":bool(promising and per_event["paired_low"]>=1.30),"ablation_identity_delta":0.0}

def acquire(cache,log):
    files=expected_inputs()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        records=list(ex.map(lambda kv:fetch(kv[0],kv[1],cache),expected_inputs(False).items()))
    if all(r["status"]=="ok" for r in records):
        try: check_sources(cache)
        except Exception as exc:
            records.append({"file":"source_validation","status":"failed","message":str(exc)})
        else:
            for k in ("original_catalog.json","viewer_catalog.json"):
                records.append(fetch(k,files[k],cache))
    log.write_text(json.dumps(records,indent=2)+"\n")
    return records

def score(cache,log,output):
    records=json.loads(log.read_text());files=expected_inputs()
    require(len(records)==len(files),"incomplete ledger")
    require(len(set(r["file"] for r in records))==len(files),"duplicate ledger")
    for r in records:
        name=r["file"]
        require(r["status"]=="ok" and files.get(name)==r["source"],"access failed")
        raw=(cache/name).read_bytes()
        require(r["bytes"]==len(raw) and r["sha256"]==sha256(raw).hexdigest(),"source changed")
    grid,totals=check_sources(cache)
    a=recount_original(get_json(cache,"original_catalog.json"),grid)
    b=recount_membership(get_json(cache,"viewer_catalog.json"))
    require(a==b,"original versus stored catalog membership disagreement")
    result=summary({i:len(a[i]) for i in range(90)},totals)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["acquire","score"])
    p.add_argument("cache",type=Path);p.add_argument("access_log",type=Path);p.add_argument("summary",type=Path,nargs="?")
    a=p.parse_args();cache=outside_cache(a.cache)
    if a.mode=="acquire":
        require(a.summary is None,"acquisition cannot score")
        rr=acquire(cache,a.access_log)
        require(len(rr)==len(expected_inputs()) and all(r["status"]=="ok" for r in rr),"acquisition incomplete; inspect access log")
    else:
        require(a.summary is not None,"separate locked output required")
        score(cache,a.access_log,a.summary)
if __name__=="__main__": main()
