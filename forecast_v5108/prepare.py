"""Frozen native static reporting geometry + historical macrotile correction."""
from dataclasses import dataclass
from collections import Counter
from datetime import date
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
import hashlib,json,math,struct,re
import numpy as np
from forecast_v596.acquire import external,need
from forecast_v5104 import acquire
from forecast_v5108 import ndk

GEOM_SHA="abce944a1acaa524d5c787829844caf3ebce0eb987d3f37fad3901e9238c1982"
SOURCE_SHA="5d0030a611f513c78edb57ca27fd936e97ca8e6addcdbdf2242e1eea9a2c792c"
CAL_START=date(2016,1,1);CAL_END=date(2021,1,1)
START=date(2024,11,1);END=date(2024,12,1)
NDAYS=(END-START).days;CAL_DAYS=(CAL_END-CAL_START).days
U=1_000_000; BINS=31
# Closed-touch intersection: conservative coverage of previous regional footprints.
EXCLUDE=((25,47,123,150),(21,26,119,123),(33,42,19,29),(35,48,5,20),
(12,33,-119,-86),(-56,-17,-77,-65),(-60,-30,155,180),(-60,-30,-180,-170),(35,42,29,45),
(-12,8,94,142),(5.7,8.2,-74.59,-72.4),(20,46,73,112),(8,21,115,130),(62,68,-26,-12),(21,25,123,130),
(-36,-21,-70,-62),(-45,-12,110,155),(47,70,-141,-112),(39,43,-129,-118),(26,46,-33,5.9),(42,49,19,30),
(10,23,-80,-57),(35,46,45.1,58),(22,34.9,45,65),(27,45,65.1,74.9),(0,21.9,30,45),(26,34.9,29.1,44),
(47,72,-180,-141.01),(33.1,47,-108,-83),(-16.95,-3,-85,-68),(28,41,-126,-110))

def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def micro(a):
    n=np.rint(a*U).astype(np.int64)
    need(np.all(np.abs(a-n/U)<=2e-6),"off-lattice geometry")
    return n
def blocked_cell(x,y,w):
    for s,n,a,b in EXCLUDE:
        if x<=round(b*U) and x+w>=round(a*U) and y<=round(n*U) and y+w>=round(s*U):return True
    return False
def group(key,width):
    x,y=key[:2]
    return ((2*x+width+360*U)//(40*U),(2*y+width+180*U)//(40*U))
@dataclass
class Grid:
    width:int
    x_anchor:int
    y_anchor:int
    mask:set
    p:dict
    info:dict
    def key(self,e):
        if not 0<=e.depth<30 or e.mw<5.95:return None
        lo=Decimal(str(e.lon));la=Decimal(str(e.lat))
        if lo==180:lo=Decimal(-180)
        if not (-180<=lo<180 and -90<=la<90):return None
        a=Decimal(self.x_anchor);b=Decimal(self.y_anchor);w=Decimal(self.width)
        x=int(((lo*U-a)/w).to_integral_value(rounding=ROUND_FLOOR))*self.width+self.x_anchor
        y=int(((la*U-b)/w).to_integral_value(rounding=ROUND_FLOOR))*self.width+self.y_anchor
        x=(x+180*U)%(360*U)-180*U
        if (x,y) not in self.mask:return None
        k=min(30,int(((Decimal(str(e.mw))-Decimal("5.95"))*10).to_integral_value(rounding=ROUND_FLOOR)))
        return (x,y,k)

def read_grid(path):
    a=np.loadtxt(path,dtype=np.float64,comments=None,ndmin=2)
    need(a.shape[1]==10 and a.shape[0]>0 and np.isfinite(a).all(),"GEAR1 ten-column finite ASCII schema")
    z=micro(a[:,:8])
    need(np.all(z[:,4]==0) and np.all(z[:,5]==30*U),"native depth support differs")
    need(np.all((a[:,9]==0)|(a[:,9]==1)) and np.all(a[:,8]>=0),"invalid flag or rates")
    dx=z[:,1]-z[:,0];dy=z[:,3]-z[:,2];w=int(dx[0])
    need(w>0 and np.all(dx==w) and np.all(dy==w) and (360*U)%w==0 and (180*U)%w==0,"nonuniform native geometry")
    x=(z[:,0]+180*U)%(360*U)-180*U;y=z[:,2]
    need(np.all((z[:,0]>=-180*U)&(z[:,0]<360*U)) and np.all(x+w<=180*U)
         and np.all((y>=-90*U)&(y+w<=90*U)),"native bounds or dateline crossing")
    xa=int(x.min());ya=int(y.min())
    need(np.all((x-xa)%w==0) and np.all((y-ya)%w==0),"inconsistent native lattice")
    m=z[:,6];k=(m-5_950_000)//100_000
    need(np.all(m==5_950_000+100_000*k) and np.all((k>=0)&(k<BINS)),"unexpected magnitude bins")
    need(np.all(z[k<30,7]==m[k<30]+100_000) and np.all(z[k==30,7]>=9_050_000)
         and len(set(z[k==30,7].tolist()))==1,"ordinary or terminal magnitude upper bounds")
    order=np.lexsort((k,y,x))
    x=x[order];y=y[order];k=k[order];flag=a[order,9];rate=a[order,8]
    need(len(k)%BINS==0,"incomplete native magnitude rows")
    cells=len(k)//BINS; xr=x.reshape(cells,BINS);yr=y.reshape(cells,BINS)
    kr=k.reshape(cells,BINS);fr=flag.reshape(cells,BINS);rr=rate.reshape(cells,BINS)
    need(np.all(xr==xr[:,0,None]) and np.all(yr==yr[:,0,None])
         and np.all(kr==np.arange(BINS)) and np.all(fr==fr[:,0,None]),"duplicate, missing or inconsistent native cell bins")
    allcells=list(zip(map(int,xr[:,0]),map(int,yr[:,0])))
    need(len(set(allcells))==cells,"duplicate spatial cell")
    p={};mask=set();nactive=0
    for i,(a0,b0) in enumerate(allcells):
        if fr[i,0]!=1:continue
        nactive+=1
        if blocked_cell(a0,b0,w):continue
        mask.add((a0,b0))
        for j,r in enumerate(rr[i]):p[(a0,b0,j)]=float(r)
    total=math.fsum(p.values())
    need(bool(mask) and total>0 and math.isfinite(total),"empty active map")
    p={k:v/total for k,v in p.items()}
    g=Grid(w,xa,ya,mask,p,{"native_width_degrees":w/U,"source_cells":cells,
        "source_active_cells":nactive,"eligible_active_cells":len(mask),"eligible_space_magnitude_bins":len(p),
        "magnitude_lower":5.95,"terminal_lower":8.95,"terminal_numeric_upper":int(np.max(z[:,7]))/U,
        "depth_km":[0,30],"excluded_rectangles":len(EXCLUDE),
        "eligible_mask_sha256":hashlib.sha256("".join(f"{a},{b}\n" for a,b in sorted(mask)).encode()).hexdigest()})
    return g

def fingerprint(p):
    h=hashlib.sha256()
    for k,v in sorted(p.items()):h.update(struct.pack(">iiid",*k,v))
    return h.hexdigest()

def allocation(p,width,cal):
    pmass=Counter()
    for key,v in p.items():pmass[group(key,width)]+=v
    gm=Counter()
    for key,n in cal.items():gm[group(key,width)]+=n
    count=sum(gm.values())
    need(count>0 and all(pmass[g]>0 for g,n in gm.items() if n>0),"missing positive calibration group mass")
    def arm(weight):
        a={}
        for k,v in p.items():
            g=group(k,width);r=pmass[g]
            a[k]=v*((1-weight)+weight*(gm[g]/count)/r) if r>0 else 0.
        need(abs(math.fsum(a.values())-1)<1e-9,"corrected map normalization")
        return a
    return {"baseline":p,"candidate":arm(.5),"quarter":arm(.25)}

def prepare(cache,ledger):
    cache=external(cache);need(digest(ledger)==SOURCE_SHA,"source ledger SHA mismatch")
    a=json.loads(Path(ledger).read_bytes())
    need(a.get("status")=="acquisition_complete" and not a["rate_values_read"] and not a["calibration_values_read"] and not a["target_values_read"],"source ledger gate")
    rows=[x for x in a["records"] if x["status"]=="ok"]
    need(len(rows)==2 and {x["file"] for x in rows}==set(acquire.SPECS),"source inventory")
    for r in rows:acquire.verify_file(cache/r["file"],r)
    geom=Path(__file__).resolve().parents[1]/"results/v5.106/geometry.json"
    need(digest(geom)==GEOM_SHA,"geometry diagnostic lock mismatch")
    g=read_grid(cache/acquire.GEAR1_NAME)
    need(g.info["source_cells"]==16200 and g.info["source_active_cells"]==16200 and g.width==2*U,"diagnostic native geometry differs")
    cal=Counter();years=Counter();all_years=Counter();clock_audit=Counter()
    for e in ndk.read_ndk(cache/acquire.GCMT_NAME,start=CAL_START,end=CAL_END,source_end=CAL_END,clock_audit=clock_audit):
        all_years[e.origin.year]+=1
        k=g.key(e)
        if k is not None:cal[k]+=1;years[e.origin.year]+=1
    need(set(years)==set(range(2016,2021)) and set(all_years)==set(years),"calibration missing eligible years")
    a=allocation(g.p,g.width,cal)
    count=sum(cal.values())
    info={"status":"forecast_gate_passed","source_ledger_sha256":SOURCE_SHA,"target_values_read":False,"assessment_score":None,
          "geometry_diagnostic_sha256":GEOM_SHA,"geometry":g.info,"calibration_days":CAL_DAYS,"calibration_reports":count,
          "reference_clock_same_day_carry_records":clock_audit["same_day_carries"],
          "calibration_counts_by_year":{str(y):years[y] for y in sorted(years)},
          "expected_count_all_arms":count/CAL_DAYS*NDAYS,
          "normalized_map_fingerprints":{name:fingerprint(v) for name,v in a.items()}}
    return g,a,info

def write(p,r):
    with Path(p).open("x") as f:json.dump(r,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")

if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("cache","ledger","out"):cli.add_argument(n,type=Path)
    args=cli.parse_args();out=external(args.out);need(not out.exists(),"fresh ledger")
    try:_,_,result=prepare(args.cache,args.ledger)
    except Exception as e:
        # Only code-controlled ValueError messages; parser suppresses raw events.
        msg=str(e)[:250] if isinstance(e,ValueError) and not any(x in str(e).lower() for x in ("convert", "at row", "at line", "invalid literal", "could not", "unexpected token")) else "source preparation failed"
        msg=re.sub(r"NDK record \d+: ", "NDK record: ",msg)
        result={"status":"blocked","stage":"geometry_calibration","error_type":type(e).__name__,
                "error":msg,"target_values_read":False,"assessment_score":None}
    write(out,result);print(result["status"],result.get("error"))
    raise SystemExit(0 if result["status"]=="forecast_gate_passed" else 1)
