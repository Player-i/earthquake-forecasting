"""Geometry-only diagnostic, never materializes original rate or catalog columns."""
import argparse, json
from pathlib import Path
import numpy as np
import h5py
from forecast_v589.run import (verify_gates, daily_sets, external, check, filehash, ARTIFACTS, META,
                              digest, load_grid, native_rates, grid_codes, TOL, START)
from datetime import timedelta
ROOT=Path(__file__).resolve().parents[1]
PIN="d94050f8ce8c11710d0529c00776a3ff089a47ada303d62b2d596b3db8611069"

def unique_summary(v):
    vals,counts=np.unique(v,return_counts=True)
    return {"min":float(vals[0]),"max":float(vals[-1]),"distinct":len(vals),
            "first_four":[float(x) for x in vals[:4]],"last_four":[float(x) for x in vals[-4:]]}

def residual(v,scale,offset=0):
    r=np.abs(v-(np.rint((v-offset)*scale)/scale+offset))
    return {"max_abs":float(r.max()),"over_v589_tolerance":int((r>TOL).sum())}

def frequency(v):
    vals,cts=np.unique(v,return_counts=True)
    # Not a full raw array: report all frequencies only for genuinely discrete edges.
    return {"distinct":len(vals),"frequencies":[[float(x),int(y)] for x,y in zip(vals,cts)]
            if len(vals)<=100 else None,"endpoint_summary":unique_summary(v)}

def summarize(geometry,flag,grid):
    a=np.asarray(geometry,dtype=np.float64);flag=np.asarray(flag,dtype=np.float64).reshape(-1)
    check(a.ndim==2 and a.shape[1]==8 and len(a)>0 and len(a)==len(flag),"native geometry layout")
    check(np.isfinite(a).all() and np.isfinite(flag).all(),"nonfinite geometry/flag")
    cols={}
    for i,name in enumerate(("lon_min","lon_max","lat_min","lat_max","depth_min","depth_max","mag_min","mag_max")):
        v=a[:,i];s=unique_summary(v)
        if i<4:s.update(lattice_expected=residual(v,10),half_cell_shift=residual(v,10,.05))
        elif i>=6:s.update(lattice_expected=residual(v,10,3.95),integer_tenths=residual(v,10),distribution=frequency(v))
        else:s.update(expected_depth_max_abs_residual=float(np.abs(v-(0 if i==4 else 30)).max()),distribution=frequency(v))
        cols[name]=s
    corners={(int(x),int(y)) for x,y in np.rint(a[:,[0,2]]*10).astype(np.int64)}
    # Deliberately ignore rates: fake zero column is only for geometry-validator replay.
    z=np.column_stack((a,np.zeros(len(a)),flag))
    try:
        native_rates(z,grid_codes(grid));replay={"geometry_gate_passed_with_synthetic_rates":True}
    except Exception as e:
        replay={"geometry_gate_passed_with_synthetic_rates":False,"error_type":type(e).__name__,"error":str(e)}
    return {"rows":len(a),"geometry_columns":cols,"widths":{"longitude":unique_summary(a[:,1]-a[:,0]),
            "latitude":unique_summary(a[:,3]-a[:,2]),"magnitude":unique_summary(a[:,7]-a[:,6])},
            "flag_frequencies":frequency(flag),"rounded_corner_overlap":{"native":len(corners),"canonical":len(grid),
            "intersection":len(corners&grid),"extra":len(corners-grid),"missing":len(grid-corners)},
            "first_two_geometry_rows":a[:2].tolist(),"last_two_geometry_rows":a[-2:].tolist(),
            "geometry_replay":replay}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","acquisition","metadata","v589_acquisition","cache","out"):p.add_argument(name,type=Path)
    a=p.parse_args();out=external(a.out)
    check(not out.exists(),"fresh external output required")
    report={"assessment_score":None,"rate_values_read":False,"target_payloads_fetched":False,"status":"blocked"}
    try:
        check(filehash(a.v589_acquisition)==PIN,"V5.89 ledger hash drift")
        ledger=json.loads(a.v589_acquisition.read_text())
        check(ledger["status"]=="blocked" and ledger["stage"]=="native_forecast_only_grid_gate" and ledger["error"]=="off-lattice native geometry","unexpected V5.89 gate")
        sh,days=verify_gates(a.source,a.acquisition,a.metadata)
        check(ledger["hdf5_sha256"]==sh and ledger["q1_available_days"]==days and days[0]==3,"V5.89 source/date drift")
        check(len(ledger["records"])==len(META) and {r["file"] for r in ledger["records"]}==set(META),"prior metadata-only ledger")
        for r in ledger["records"]:
            k=r["file"];p=external(a.cache/k);u,n,h=ARTIFACTS[k];b=p.read_bytes()
            check(r["status"]=="ok" and r["source"]==u and n==len(b)==r["bytes"] and h==digest(b)==r["sha256"],"prior geometry hash mismatch")
        grid=load_grid(a.cache)
        with h5py.File(a.source,"r") as f:
            ds=daily_sets(f,days)[days[0]]
            geometry=ds[:,:8] # no original rate column
            flags=ds[:,9]
        report.update(hdf5_sha256=sh,diagnostic_date=(START+timedelta(days=days[0])).isoformat(),**summarize(geometry,flags,grid))
        report["status"]="geometry_diagnostic_completed"
    except Exception as e:
        report.update(error_type=type(e).__name__,error=str(e))
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"])
    return 0 if report["status"]=="geometry_diagnostic_completed" else 1
if __name__=="__main__":raise SystemExit(main())
