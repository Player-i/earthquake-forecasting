"""Frozen original CSEP scalar transfer, gated acquire then score."""
import argparse, hashlib, json, math, random, urllib.request
from collections import Counter
from datetime import date,timedelta
from decimal import Decimal as D, ROUND_FLOOR
from pathlib import Path
import h5py
import numpy as np
from forecast_v588.audit import verify_source, inspect_structure, hard, PAT
from forecast_v576.run import validate_grid, inside, win, TEMPLATE, SOURCE, VIEW

ROOT=Path(__file__).resolve().parents[1]
START=date(2017,1,1)
C=.95
ARTIFACTS={
"template.xml":(TEMPLATE,10171636,"174606ce96cbb2f13a85fdecba5e1545fd71c99927e51de912fc7ad1e33f2937"),
"grid.json":(VIEW+"grid.json",113450,"37fa4cdeb70667f67fb63a88aecffcea324796f924ec9f39632a482c6104cf22"),
"config.yml":(SOURCE+"config.yml",944,"6363846bb94e602253ed1e8f5a98d73acb6352579f911225e55c4f48fceba392"),
"original_catalog.json":(SOURCE+"catalog.json",740453,"1dbc7d66bb3a56088b4d941f812436cc76ba62531c3e85d73c557cf69485c6bf"),
"viewer_catalog.json":(VIEW+"catalog.json",None,None)}
META=tuple(ARTIFACTS)[:3]
TARGET=tuple(ARTIFACTS)[3:]
NBIN=51
TOL=2e-5
ACQ_PIN="5444706f96fff4c48d296ec221af496241cb9635dc74f453b3b4eeeea40760ff"
META_PIN="a230f70491d534ce019b27bc1cbaa118233a3aec74736c2e17f98f55c2736118"
DIAG_PIN="f0d25828eca775767aa09bded46be37d9f5e0d6d0f06b4ae304595cd4ce85555"
SOURCE_PIN="b5bb4ba8a0abb8919be21ddeb0dbc9acb70ed33c03302ddb0b9c084a093e07fd"

def check(x,label):
    if not x: raise ValueError(label)
def digest(b): return hashlib.sha256(b).hexdigest()
def filehash(p): return digest(p.read_bytes())
def no_git(p): return ROOT!=p and ROOT not in p.parents and all(not (x/".git").exists() for x in (p,*p.parents))
def external(p):
    check(p==p.resolve() and no_git(p),"external non-Git path required")
    return p
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args): return None

def fetch(cache,name,records):
    u,n,h=ARTIFACTS[name]
    row={"file":name,"source":u}
    records.append(row)
    try:
        cap=n if n is not None else 10_000_000
        with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(u,headers={"User-Agent":"CSEP-research-replay/1.0"}),timeout=45) as r:
            check(r.status==200,"HTTP status not 200")
            b=r.read(cap+1)
        row.update(bytes=len(b),sha256=digest(b))
        check(len(b)<=cap and (n is None or n==len(b)) and (h is None or h==digest(b)),"pinned artifact mismatch")
        with (cache/name).open("xb") as f:f.write(b)
        row["status"]="ok"
    except Exception as e:
        row.update(status="failed",error_type=type(e).__name__,error=str(e),http_status=getattr(e,"code",None))
        raise

def validate_artifacts(cache,records):
    check(len(records)==len(ARTIFACTS) and {r["file"] for r in records}==set(ARTIFACTS),"ledger inventory")
    for r in records:
        k=r["file"];u,n,h=ARTIFACTS[k];p=cache/k
        check(p.is_file() and not p.is_symlink(),"cache file unavailable or symlink")
        b=p.read_bytes()
        check(r["status"]=="ok" and r["source"]==u and r["bytes"]==len(b)
              and r["sha256"]==digest(b) and (n is None or n==len(b)) and (h is None or h==digest(b)),"artifact digest changed")

def load_grid(cache):
    config=(cache/"config.yml").read_text()
    for val in ("start_date: 2017-01-01T00:00:00","end_date: 2017-04-01T00:00:00","horizon: 1days",
                "region: california_relm_region","mag_min: 3.95","mag_max: 8.95","depth_min: 0","depth_max: 30",
                "catalog: catalog.json","pycsep_version: v0.8.2"):
        check(val in config,"config contract")
    return validate_grid(json.loads((cache/"grid.json").read_bytes()),(cache/"template.xml").read_bytes())

def cellcode(lon,lat): return (lon+1800)*1800+(lat+900)
def grid_codes(grid): return np.array(sorted(cellcode(x,y) for x,y in grid),dtype=np.int64)
def expected_keys(codes): return (codes[:,None]*NBIN+np.arange(NBIN)).ravel()

def lattice(a,scale,offset=0):
    ix=np.rint((a-offset)*scale).astype(np.int64)
    check(np.all(np.abs(a-(ix/scale+offset))<=TOL),"off-lattice native geometry")
    return ix

def native_rates(array,codes):
    a=np.asarray(array,dtype=np.float64)
    check(a.ndim==2 and a.shape[1]==10 and a.shape[0]>0 and np.isfinite(a).all(),"invalid native rows")
    x=lattice(a[:,0],10);xx=lattice(a[:,1],10)
    y=lattice(a[:,2],10);yy=lattice(a[:,3],10)
    check(np.all((x>=-1800)&(x<1800)&(y>=-900)&(y<900)&(xx==x+1)&(yy==y+1)),"invalid spatial bounds")
    check(np.all(np.abs(a[:,4])<=TOL) and np.all(np.abs(a[:,5]-30)<=TOL),"native depth mismatch")
    m=lattice(a[:,6],10,3.95)
    check(np.all((m>=0)&(m<NBIN)),"native magnitude lower bounds")
    terminal=(m==NBIN-1)
    check(np.all(np.abs(a[terminal,7]-10.)<=TOL),"native terminal upper sentinel")
    mm=lattice(a[~terminal,7],10,3.95)
    check(np.all(mm==m[~terminal]+1),"native ordinary magnitude upper bounds")
    rate=a[:,8];flag=a[:,9]
    check(np.all(rate>=0) and np.all((flag==0)|(flag==1)),"invalid rate or mask")
    keys=cellcode(x,y)*NBIN+m
    ordered=np.argsort(keys);sortkeys=keys[ordered]
    check(np.all(sortkeys[1:]>sortkeys[:-1]),"duplicate native cell/bin")
    active=ordered[flag[ordered]==1]
    check(np.array_equal(keys[active],expected_keys(codes)),"native active mask/bins mismatch")
    return rate[active]

def verify_gates(source,acq,meta):
    check(filehash(ROOT/"results/v5.90/geometry.json")==DIAG_PIN,"frozen V5.90 geometry ledger changed")
    check(filehash(acq)==ACQ_PIN and filehash(meta)==META_PIN,"frozen source ledgers changed")
    sh=verify_source(source,acq); md=json.loads(meta.read_text())
    check(sh==SOURCE_PIN,"frozen original HDF5 SHA mismatch")
    check(md.get("status")=="metadata_contract_passed" and md.get("dataset_values_read") is False and md.get("hdf5_sha256")==sh,"V5.88 gate not passed")
    with h5py.File(source,"r") as f:
        actual=inspect_structure(f)
    check(all(md.get(k)==v for k,v in actual.items()),"V5.88 metadata contract drift")
    dates=[(date.fromisoformat(x)-START).days for x in md["q1_2017_available_days"]]
    check(dates==sorted(set(dates)) and dates and all(0<=v<90 for v in dates),"Q1 original dates")
    return sh,dates

def daily_sets(f,days):
    found={}
    for y in f:
        yr=hard(f,y,h5py.Group)
        for m in yr:
            mo=hard(yr,m,h5py.Group)
            for k in mo:
                mon,day,year=map(int,PAT.findall(k)[0])
                i=(date(year,mon,day)-START).days
                if i in days: found[i]=hard(mo,k,h5py.Dataset)
    check(set(found)==set(days),"native available-day drift")
    return found

def forecast_gate(source,codes,days):
    with h5py.File(source,"r") as f:
        ds=daily_sets(f,days)
        for i in days:
            native_rates(ds[i][:],codes)
    return len(days)

def target_bin(lat,lon,depth,mag,grid):
    lat,lon,depth,mag=(D(str(x)) for x in (lat,lon,depth,mag))
    check(all(v.is_finite() for v in (lat,lon,depth,mag)),"nonfinite target")
    if not (D("3.95")<=mag and 0<=depth<30 and inside(lon,lat,grid)): return None
    x,y=(int((x*10).to_integral_value(rounding=ROUND_FLOOR)) for x in (lon,lat))
    m=min(NBIN-1,int(((mag-D("3.95"))*10).to_integral_value(rounding=ROUND_FLOOR)))
    return cellcode(x,y)*NBIN+m

def recount(orig,viewer,grid):
    expected={i:{} for i in range(90)};seen=set()
    for ident,t,lat,lon,depth,mag in orig["catalog"]:
        check(isinstance(ident,str) and ident and (ident,t) not in seen,"source target identity")
        seen.add((ident,t));i=win(t)
        key=target_bin(lat,lon,depth,mag,grid)
        if i in expected and key is not None:
            check(D(str(mag))<D("9.05"),"native overflow target outside viewer finite support")
            check(1000<=t%86400000<86399000,"ambiguous target at daily midnight boundary")
            expected[i][(ident,t)]=key
    test=viewer["testing"];f=test["filters"]
    check(all(f.get(k)==v for k,v in {"region":"california_relm_region","mag_min":D("3.95"),"mag_max":D("8.95"),"depth_min":0,"depth_max":30}.items()),"viewer filters")
    fields=("id","t","lat","lon","depth","mag","w")
    check(all(len(test[k])==test["n"] for k in fields),"viewer columns")
    displayed={i:{} for i in range(90)}
    for ident,t,lat,lon,depth,mag,w in zip(*(test[k] for k in fields)):
        i=win(t);key=target_bin(lat,lon,depth,mag,grid)
        check(isinstance(ident,str) and ident and i in displayed and w==[i] and key is not None and (ident,t) not in displayed[i],"viewer target membership")
        displayed[i][(ident,t)]=key
    check(displayed==expected,"original/viewer membership or assigned-bin mismatch")
    return {i:Counter(v.values()) for i,v in expected.items()}

def likelihood(rates,counts,keys,c=C):
    ix=np.searchsorted(keys,tuple(counts))
    check(np.all(ix<len(keys)) and all(keys[j]==k for j,k in zip(ix,counts)),"target outside active bin mask")
    n=np.array(list(counts.values()),dtype=np.int64)
    check(np.all(n>0),"invalid event multiplicities")
    event_rates=rates[ix]
    check(np.all(event_rates>0),"positive target with zero native bin rate")
    total=int(n.sum());lam=math.fsum(rates);scaled=math.fsum(c*rates)
    def count_ll(exposure):
        return -exposure+(total*math.log(exposure) if total else 0.)-math.lgamma(total+1)
    def joint_ll(s,exposure):
        return -exposure+math.fsum(int(v)*math.log(s*r)-math.lgamma(int(v)+1) for v,r in zip(n,event_rates))
    cb,cc=count_ll(lam),count_ll(scaled)
    jb,jc=joint_ll(1.,lam),joint_ll(c,scaled)
    delta=total*math.log(c)+(1-c)*lam
    check(math.isclose(cc-cb,delta,rel_tol=1e-10,abs_tol=1e-8) and math.isclose(jc-jb,delta,rel_tol=1e-10,abs_tol=1e-8),"joint/count integrated delta mismatch")
    return {"n":total,"lambda":lam,"delta":delta,"count_baseline":cb,"count_candidate":cc,"joint_baseline":jb,"joint_candidate":jc}

def ratio(n,d):return math.exp(n/d) if d else None
def pct(v,p):
    if not v:return None
    k=p*(len(v)-1);return sorted(v)[math.floor(k) if p<.5 else math.ceil(k)]
def summarize(rows):
    def block(rr):return (len(rr),sum(r["n"] for r in rr),math.fsum(r["delta"] for r in rr))
    b=[block([r for i,r in rows.items() if i//7==j]) for j in range(13)]
    k,n,z=block(list(rows.values()));rng=random.Random(589);dvals=[];nvals=[];zero_n=0;zero_k=0
    for _ in range(10000):
        draw=[b[rng.randrange(13)] for __ in range(13)]
        dk,dn,dz=(sum(v[j] for v in draw) for j in range(3))
        if dk:dvals.append(dz/dk)
        else:zero_k+=1
        if dn:nvals.append(dz/dn)
        else:zero_n+=1
    def metrics(den,values):
        if not den:return None
        return {"gain":ratio(z,den),"paired_low":math.exp(pct(values,.025)) if values else None,
                "paired_high":math.exp(pct(values,.975)) if values else None}
    per_day,per_report=metrics(k,dvals),metrics(n,nvals)
    active=block([r for r in rows.values() if r["n"]]);quiet=block([r for r in rows.values() if not r["n"]])
    lam=math.fsum(r["lambda"] for r in rows.values())
    loo=[ratio(z-d,n-m) for _,m,d in b if n>m]
    promising=bool(per_report and all(x["gain"]>1 and x["paired_low"] is not None and x["paired_low"]>1 for x in (per_day,per_report)) and active[2]>=0)
    return {"available_days":k,"reports":n,"active_days":active[0],"quiet_days":quiet[0],
            "delta_nats":z,"active_delta_nats":active[2],"quiet_delta_nats":quiet[2],
            "expected_count_issued":lam,"expected_count_scaled":C*lam,
            **{key:math.fsum(r[key] for r in rows.values()) for key in ("count_baseline","count_candidate","joint_baseline","joint_candidate")},
            "per_report":per_report,"per_day":per_day,"bootstrap_zero_day_draws":zero_k,"bootstrap_zero_report_draws":zero_n,
            "outcome_free_ceiling_per_day":ratio((1-C)*lam,k),
            "outcome_free_ceiling_per_report_if_positive":math.exp(math.log(C)+(1-C)*lam),
            "leave_one_week_out_per_report":[min(loo),max(loo)] if loo else None,
            "identity_ablation_delta_nats":0.0,"conditional_spatial_magnitude_gain_nats":0.0,
            "promising":promising,"diagnostic_gate_1_30":bool(promising and per_report["paired_low"]>=1.30)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("acquire","score"))
    for k in ("source","original_acquisition","metadata","cache","access"):p.add_argument(k,type=Path)
    p.add_argument("output",nargs="?",type=Path);a=p.parse_args()
    output=external(a.access if a.mode=="acquire" else a.output)
    check(not output.exists(),"fresh external output required")
    cache=external(a.cache)
    report={"status":"blocked","assessment_score":None,"stage":"V5.85_and_V5.88_gate","records":[]}
    try:
        h,days=verify_gates(a.source,a.original_acquisition,a.metadata)
        report.update(hdf5_sha256=h,v585_ledger_sha256=filehash(a.original_acquisition),v588_ledger_sha256=filehash(a.metadata),v590_ledger_sha256=DIAG_PIN,q1_available_days=days)
        if a.mode=="acquire":
            cache.mkdir(mode=0o700,exist_ok=False);report["stage"]="canonical_grid"
            for name in META:fetch(cache,name,report["records"])
            grid=load_grid(cache);codes=grid_codes(grid)
            report["stage"]="native_forecast_only_grid_gate"
            report["validated_days"]=forecast_gate(a.source,codes,days)
            report["stage"]="catalog_access_hash_only"
            for name in TARGET:fetch(cache,name,report["records"])
            report.update(status="acquisition_complete",stage="await_access_ledger_commit",target_values_parsed=False)
        else:
            ledger=json.loads(a.access.read_text())
            check(ledger.get("status")=="acquisition_complete" and ledger.get("target_values_parsed") is False and ledger.get("validated_days")==len(days) and all(report[k]==ledger.get(k) for k in ("hdf5_sha256","v585_ledger_sha256","v588_ledger_sha256","v590_ledger_sha256","q1_available_days")),"committed acquisition ledger mismatch")
            validate_artifacts(cache,ledger["records"])
            grid=load_grid(cache);codes=grid_codes(grid)
            report["stage"]="target_membership"
            read=lambda k:json.loads((cache/k).read_bytes(),parse_float=D)
            counts=recount(read(TARGET[0]),read(TARGET[1]),grid)
            report["stage"]="original_joint_score"
            rows={};keys=expected_keys(codes)
            with h5py.File(a.source,"r") as f:
                ds=daily_sets(f,days)
                for i in days: rows[i]=likelihood(native_rates(ds[i][:],codes),counts[i],keys)
            report.update(status="complete",stage="summary",assessment_score=summarize(rows),access_ledger_sha256=filehash(a.access))
    except Exception as e:
        report.update(error_type=type(e).__name__,error=str(e))
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"],report["stage"])
    return 0 if report["status"]!="blocked" else 1
if __name__=="__main__":raise SystemExit(main())
