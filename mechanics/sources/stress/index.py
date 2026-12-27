"""Build georeferenced, unit-preserving point tables for archived static stress scenarios."""
import csv, pathlib,math
from statistics import mean
from scipy.io import loadmat
import numpy as np
P=pathlib.Path
origins={'RC':(35.771,-117.599),'LA':(42.339,13.381),'UM':(43.0305,12.8622)}
with open('SOURCES.csv') as meta:
 for row in csv.DictReader(meta):
  import hashlib
  assert hashlib.sha256(P(row['file']).read_bytes()).hexdigest()==row['sha256']
with open('static_index.csv','w') as fw:
 out=csv.writer(fw)
 out.writerow(['dataset','region','use_after_utc','lat','lon','depth_km','cfs_source_units','positive','source_file','source_row_or_patch'])
 for path in sorted(P('raw/hanagan').rglob('*synthetic*_FM_stress.txt')):
  region=path.parent.parent.name
  phi,lam=origins[region]
  with path.open() as s:
   rows=csv.DictReader(s,delimiter='\t')
   for k,row in enumerate(rows,start=2):
    lat=phi+math.degrees(float(row['x1'])/6371.0088)
    lon=lam+math.degrees(float(row['x2'])/(6371.0088*math.cos(math.radians(phi))))
    z=float(row['x3']); cfs=float(row['cfs'])
    assert all(map(math.isfinite,[lat,lon,z,cfs])) and z>=0
    out.writerow(['hanagan',region,'2022-02-26T00:00:00Z',f'{lat:.6f}',f'{lon:.6f}',f'{z:.5f}',cfs,int(cfs>0),path,k])
 for path in sorted(P('raw/pamir').glob('*_risk.gmt')):
  with path.open() as f:
   for k,h in enumerate(f,start=1):
    assert h.startswith('> -Z')
    cfs=float(h[4:])
    points=[list(map(float,next(f).split())) for i in range(5)]
    assert points[0]==points[-1]
    lon,lat,z=[mean(coords) for coords in zip(*points[:-1])]
    assert all(map(math.isfinite,[lat,lon,z,cfs])) and z<=0
    out.writerow(['pamir',path.stem.split('_')[0],'2023-04-18T00:00:00Z',f'{lat:.6f}',f'{lon:.6f}',f'{-z:.5f}',cfs,int(cfs>0),path,k])
with open('dynamic_summary.csv','w') as fw:
 out=csv.writer(fw)
 out.writerow(['source_file','component','receiver','depth_km','samples','min_s','max_s','peak_abs_unfiltered_kPa'])
 for path in sorted(P('raw/dynamic').rglob('*.mat')):
  raw=loadmat(path,squeeze_me=True)
  for k in sorted(raw):
   if not k.startswith('T_'):continue
   v=raw[k]
   assert np.isfinite(v).all()
   out.writerow([path,k[:-1],{'1':'20 km SE of Parkfield','2':'30 km NW of Parkfield'}[k[-1]],22,len(v),np.min(raw['t']),np.max(raw['t']),float(np.max(np.abs(v))/1000)])
