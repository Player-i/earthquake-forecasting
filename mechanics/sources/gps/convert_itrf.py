"""Convert ITRF2000 GPS Cartesian positions and velocities to geodetic and ENU velocities."""
from pathlib import Path
from math import sin,cos,sqrt,atan2,hypot,degrees
import csv
root=Path(__file__).resolve().parent
lines=(root/'ITRF2000_GPS.SSC.txt').read_text().splitlines()[7:-2]
assert len(lines)==2*369
a=6378137.0
f=1/298.257222101  # GRS80
e2=2*f-f*f
stations={}
for p,v in zip(lines[::2],lines[1::2]):
    assert p[:9]==v[:9] and p[29:32]=='GPS'
    x,y,z=map(float,p[37:].split()[:3])
    vx,vy,vz,sx,sy,sz=(float(n)*1000 for n in v[37:].split()[:6])
    lon=atan2(y,x)
    hxy=hypot(x,y)
    lat=atan2(z,hxy*(1-e2))
    for _ in range(8):
        radius=a/sqrt(1-e2*sin(lat)**2)
        lat=atan2(z+e2*radius*sin(lat),hxy)
    sl,cl,sp,cp=sin(lon),cos(lon),sin(lat),cos(lat)
    mat=[(-sl,cl,0),(-sp*cl,-sp*sl,cp),(cp*cl,cp*sl,sp)]
    enu=[i*vx+j*vy+k*vz for i,j,k in mat]
    sigma=[sqrt((i*sx)**2+(j*sy)**2+(k*sz)**2) for i,j,k in mat]
    assert abs(sum(r*r for r in enu)-(vx*vx+vy*vy+vz*vz))<1e-6
    stations[p[:9]]=[p[:9],p[33:37],f'{degrees(lat):.7f}',f'{degrees(lon):.7f}']+[f'{q:.6f}' for q in enu+sigma]
assert len(stations)==361
with open(root/'ITRF2000_GPS_ENU.csv','w',newline='') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow('domes station lat lon east north up sigma_e sigma_n sigma_u'.split())
    writer.writerows(stations.values())
