"""Geometry-only V5.96 mismatch diagnosis; do not interpret rate field."""
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
import argparse
import hashlib
import json
from forecast_v596.prepare import source_bytes,parse_nodes,as_decimal,longitude,lattice10,mag_index,need,MMIN,MCOUNT,TOL
ROOT=Path(__file__).resolve().parents[1]

def geometry(raw):
    all_bins=set(); active_bins=set(); flags={}; bycell=Counter(); terminal=Counter()
    for line in raw.decode("ascii").splitlines():
        if not line.strip():continue
        v=line.split()
        need(len(v)==10,"CSEP DAT ten-column schema")
        # No interpretation, arithmetic, or output of the rate field v[8].
        lo,hi,la,ua,z0,z1,ml,mh=map(as_decimal,v[:8]); f=as_decimal(v[9])
        x=lattice10(longitude(lo))%3600;y=lattice10(la)
        need(abs(hi-lo-D(".1"))<=TOL and abs(ua-la-D(".1"))<=TOL,"spatial width")
        need(-900<=y<900 and lattice10(ua)==y+1 and lattice10(longitude(hi))%3600==(x+1)%3600,"spatial bounds")
        need(abs(z0)<=TOL and abs(z1-40)<=TOL,"native depth support")
        k=mag_index(ml)
        if k==MCOUNT-1:
            need(mh>=D("9.05")-TOL,"terminal magnitude upper edge")
            terminal[mh]+=1
        else:need(abs(mh-MMIN-D(k+1)/10)<=TOL,"ordinary magnitude bounds")
        need(f in (0,1),"invalid native flag")
        cell=(x,y);key=(x,y,k)
        need(key not in all_bins,"duplicate native bin")
        all_bins.add(key);bycell[cell]+=1
        need(cell not in flags or flags[cell]==f,"flag varies within a reporting cell")
        flags[cell]=f
        if f==1:active_bins.add(key)
    need(bool(all_bins),"empty geometry")
    need(all(n==MCOUNT for n in bycell.values()),"incomplete magnitude bins")
    need(bool(terminal) and max(terminal)-min(terminal)<=TOL,"inconsistent terminal edge")
    return {"all":set(flags),"active":{c for c,f in flags.items() if f==1},
            "all_bins":all_bins,"active_bins":active_bins,"terminal_values":terminal}

def hashset(values):
    return hashlib.sha256("".join(",".join(map(str,k))+"\n" for k in sorted(values)).encode()).hexdigest()
def comparison(a,b):
    return {"first":len(a),"second":len(b),"common":len(a&b),
            "first_only":len(a-b),"second_only":len(b-a),"equal":a==b}
def summarize(c,p,q):
    out={}
    for name,g in (("PPE",p),("SUP",q)):
        out[name]={"all_cells":len(g["all"]),"active_cells":len(g["active"]),
                  "inactive_cells":len(g["all"]-g["active"]),"all_bins":len(g["all_bins"]),"active_bins":len(g["active_bins"]),
                  "native_all_vs_canonical":comparison(g["all"],c),"native_active_vs_canonical":comparison(g["active"],c),
                  "all_cell_sha256":hashset(g["all"]),"active_cell_sha256":hashset(g["active"]),
                  "active_bin_sha256":hashset(g["active_bins"]),
                  "terminal_upper_edge_min":str(min(g["terminal_values"])),"terminal_upper_edge_max":str(max(g["terminal_values"]))}
    out["canonical"]={"cells":len(c),"mask_sha256":hashset(c)}
    out["PPE_SUP"]={k:comparison(p[k],q[k]) for k in ("all","active","all_bins","active_bins")}
    out["PPE_SUP"]["terminal_edges_match"]=abs(min(p["terminal_values"])-min(q["terminal_values"]))<=TOL and abs(max(p["terminal_values"])-max(q["terminal_values"]))<=TOL
    return out

def run(cache):
    c=parse_nodes(source_bytes(cache/"nz.testing.nodes.dat"))
    p=geometry(source_bytes(cache/"nz5yrppe_c.dat"))
    q=geometry(source_bytes(cache/"nz5yrsup_c.dat"))
    return summarize(c,p,q)

def main():
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    need(a.cache.is_absolute() and a.cache==a.cache.resolve() and ROOT not in a.cache.parents,"external cache required")
    need(a.output.is_absolute() and a.output==a.output.resolve() and ROOT not in a.output.parents and not a.output.exists(),"fresh external output required")
    out={"status":"blocked","geometry_only":True,"rate_values_interpreted":False,"calibration_payload_read":False,
         "target_payload_read":False,"assessment_score":None}
    try:
        out.update(run(a.cache));out["status"]="geometry_diagnostic_complete"
    except Exception as e:out.update(error_type=type(e).__name__,error=str(e)[:150])
    with a.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False);f.write("\n")
    print(out["status"],out.get("error"))
    return 0 if out["status"]=="geometry_diagnostic_complete" else 1
if __name__=="__main__":raise SystemExit(main())
