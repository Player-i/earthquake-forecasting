"""Prepare a historical GCMT extract. Run in this directory using Python >=3.10."""
import collections
import csv
import datetime as dt
import math
import statistics
from pathlib import Path

def normalize(date, t):
    h,m,s=t.split(':')
    stamp=dt.datetime.fromisoformat(date.replace('/','-'))
    return stamp+dt.timedelta(hours=int(h),minutes=int(m),seconds=float(s))

def main():
    header='event_id,time,lat,lon,depth_km,mw,strike1,dip1,rake1,strike2,dip2,rake2,solution_type,solution_time,centroid_lat,centroid_lon,centroid_depth_km'
    out=[]
    latency=collections.defaultdict(list)
    bad_time=0
    with open('Nima-world.1962.2026.csv', newline='') as dat, open('Nima-world.1962.2026.exponents.csv',newline='') as ex:
        raw=csv.DictReader(dat)
        exponent=csv.DictReader(ex)
        for r,e in zip(raw, exponent,strict=True):
            assert r['Event']==e['Event']
            if not ('1976'<=r['date'][:4]<='2024'):continue
            t=normalize(r["date"],r["time"])
            bad_time+=float(r['time'].split(':')[2])>=60
            mw=(math.log10(float(r['Scalar_moment']))+int(e['Exponent_dyne_cm'])-16.1)*2/3
            mode,sol=r["CMT_Timestamp"].split('-')
            ts=None if sol.startswith("0000") else dt.datetime.strptime(sol.replace(" ","0"),"%Y%m%d%H%M%S")
            latency[mode].append((t, None if ts is None else (ts-t).total_seconds()/86400.))
            vals=[r[k+str(i)] for i in (1,2) for k in ('Strike','Dip','Rake')]
            for j in [0,3]:
                assert 0<=float(vals[j])<=360 and 0<=float(vals[j+1])<=90 and -180<=float(vals[j+2])<=180, vals
            out.append([r['Event'],t.isoformat(timespec='milliseconds')+'Z',r['Reference_latitude'],r['Reference_longitude'],r['Reference_depth'],f'{mw:.6f}',*vals,mode,ts.isoformat()+'Z' if ts else '',r['CENTROID_Latitude'],r['CENTROID_Longitude'],r['Depth']])
    out.sort(key=lambda r:r[1])
    assert len({r[0] for r in out})==len(out)
    with open('gcmt.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(out)
    print(len(out),'events, pre-2002 count',sum(row[1]<'2002' for row in out),'second 60 carry',bad_time)
    for mode,items in latency.items():
        days=[d for _,d in items if d is not None]
        print(mode,len(items),'timestamps',len(days),min(t for t,_ in items),max(t for t,_ in items))
        if days:
            print('days min/median/p99/max',min(days),statistics.median(days),statistics.quantiles(days,n=100)[-1],max(days))
if __name__=='__main__':
    main()
