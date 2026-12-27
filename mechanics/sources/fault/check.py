"""Cross-check pre-2002 events against Cossatot's 2015 GCMT export."""
import csv,collections,datetime as dt,sys
with open(sys.argv[1] if len(sys.argv)>1 else "gcmt.csv") as f:
    local={r["event_id"]:r for r in csv.DictReader(f) if r["time"]<'2002'}
with open("cossatot_gcmt_4_jan_2015.csv") as f:
    other={r["event_name"]:r for r in csv.DictReader(f) if r["date"]<'2002'}
mismatch=collections.Counter()
for k in local.keys() & other.keys():
    a,b=local[k],other[k]
    for field,target,factor,tol in [('lat','latitude',1,1e-6),('lon','longitude',1,1e-6),('depth_km','depth',1000,.01),('mw','Mwc',1,.0051)]+[(key+str(i),key+'_np'+str(i),1,1e-6) for i in (1,2) for key in ('strike','dip','rake')]:
        if abs(float(a[field])*factor-float(b[target]))>tol: mismatch[field]+=1
    if dt.datetime.fromisoformat(a['time'][:-1])!=dt.datetime.fromisoformat(b['datetime']):mismatch['time']+=1
print(f"pre-2002, local={len(local)}, independent={len(other)}, common={len(local.keys()&other.keys())}, mismatch={mismatch}")
