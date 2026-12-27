"""Read the 1976–2010 NDK mirror. Python 3.10 or newer."""
from prepare import normalize
import datetime as dt
import math
import csv

def main():
    header='event_id,time,lat,lon,depth_km,mw,strike1,dip1,rake1,strike2,dip2,rake2,solution_type,solution_time,centroid_lat,centroid_lon,centroid_depth_km'
    out=[]
    with open("lizstarin_all_events.ndk") as f:
        for a,b,c,d,e in zip(*[f]*5,strict=True):
            assert all(len(l)==81 for l in [a,b,c,d,e])
            ev=b[:16].strip()
            t=normalize(a[5:15],a[16:26])
            lat,lon,z=[v.strip() for v in [a[27:33],a[34:41],a[42:47]]]
            assert abs(float(lat))<=90 and abs(float(lon))<=180 and float(z)>=0
            clat,clon,cz=[v.strip() for v in [c[22:29],c[34:42],c[47:53]]]
            mode,sol=c[64:80].split('-')
            ts=None if sol.startswith("0000") else dt.datetime.strptime(sol.replace(" ","0"),"%Y%m%d%H%M%S")
            mw=(math.log10(float(e[49:56]))+int(d[:2])-16.1)*2/3
            vals=[int(e[i:j]) for i,j in [(57,60),(61,63),(64,68),(69,72),(73,75),(76,80)]]
            for j in [0,3]:
                assert 0<=vals[j]<=360 and 0<=vals[j+1]<=90 and -180<=vals[j+2]<=180, vals
            out.append([ev,t.isoformat(timespec='milliseconds')+'Z',lat,lon,z,f'{mw:.6f}',*vals,mode,ts.isoformat()+'Z' if ts else '',clat,clon,cz])
    out.sort(key=lambda r:r[1])
    assert len({r[0] for r in out})==len(out)
    with open('gcmt_legacy.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(out)
    print(len(out),'events, pre-2002 count',sum(row[1]<'2002' for row in out))
if __name__=='__main__':main()
