"""Build forecast-only request tables using local pinned archive copies. No label joins."""
from pathlib import Path
import base64, csv, gzip, hashlib, json, sys
from datetime import datetime, timezone
import pandas as pd
from crossfield.cohort import blocked,check,digest

D=Path(__file__).resolve().parent
ROOT=D.parent
W=Path(sys.argv[1])
F=W/'swarm/expansion'
H=ROOT/'results/oaf'
MD='c58cf8587a960e950d04980c837b12ae77aa05fa7029382c0714755ce7a2ef9d'
def utc(t):
    return datetime.fromtimestamp(t/1000,tz=timezone.utc).isoformat()
def urls(code,t,event):
    head=f'https://earthquake.usgs.gov/product/oaf/{code}/us/{t}/'
    return dict(forecast_url=head+'forecast.json',history_url=head+'forecast_data.json',
                metadata_url=f'https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventid={event}&includesuperseded=true')
def write(name,rows):
    with (D/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def checkhash(p,h):
    check(digest(p)==h,'Source mismatch '+str(p))
def manifest():
    data=(W/'chron/manifest.jsonl').read_bytes()+(W/'recheck_manifest/additions.jsonl').read_bytes()
    check(hashlib.sha256(data).hexdigest()=='42a8cf93a7471a3331887d155efd4a7413a3576d80fe61ed70c6745738697486','Manifest mismatch')
    return {r['path']:r for r in map(json.loads,data.splitlines())}
def historical(files):
    checkhash(H/'manifest.csv','9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60')
    old=pd.read_csv(H/'issues.csv').query('n3>=1')
    m=pd.read_csv(H/'manifest.csv').rename(columns={'event':'id'})
    x=old.merge(m,on=['id','t0','index_time'],validate='one_to_one').merge(
        pd.read_csv(H/'controls.csv'),on='id',validate='one_to_one')
    check(len(x)==47 and (x['update']==x.update_time).all(),'Invalid old list')
    rows=[]
    for r in x.itertuples():
        name='raw/oaf/'+r.vid+'.json'
        found=name in files and files[name]['sha256']==r.forecast_sha256
        check(r.source=='us' and r.update<=r.index_time<r.t0,'Bad historical record')
        if found:
            path=F/'verified'/f'{r.update}.json'
            checkhash(path,r.forecast_sha256)
            dst=D/'cache'/str(r.update)/'forecast.json'
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                dst.write_bytes(path.read_bytes())
            checkhash(dst,r.forecast_sha256)
        rows.append(dict(event=r.id,code=r.code,update_time=r.update,index_time=r.index_time,t0=r.t0,t1=r.t1,
            week_utc=utc(r.t0),creation=r.creation_time,n3=r.n3,n4=r.n4,n5=r.n5,n6=r.n6,n7=r.n7,
            published_m4=r.p4,forecast_sha256=r.forecast_sha256,data_sha256=r.data_sha256,
            bundled=int(found),**urls(r.code,r.update,r.id)))
    write('historical.csv',rows)
    print('Historical active sequences',len(rows),'bundled forecasts',sum(r['bundled'] for r in rows))
def leads(files):
    src=F/'quake_rows.json.gz'
    checkhash(src,MD)
    # Project only identifiers, magnitude definitions and clocks from the external kit.
    items=[(r['seq'],r['issued'],r['t0'],r['t1']) for r in json.load(gzip.open(src))['rows']
           if r['kind']=='bin' and r['window']=='1 Week' and r['mag']==4]
    seen,_=blocked(W/'oaf/files/data')
    x=pd.DataFrame(items,columns=['event','issued','t0','t1'])
    check((x.t1-x.t0==604800000).all(),'Nonweekly data')
    new=x[~x.event.str.casefold().isin(seen)]
    print('M4 weekly rows / IDs / unscreened leads',len(x),x.event.nunique(),new.event.nunique())
    rows=[]
    for event,a in new.groupby('event'):
        early=a[a.issued<a.t0].sort_values('issued')
        if early.empty:
            continue
        r=early.iloc[0]
        t=int(r.issued)
        name=f'raw/events/{event}.geojson.gz'
        index=fore=hist=''
        if name in files:
            path=F/Path(name).name
            checkhash(path,files[name]['sha256'])
            z=json.load(gzip.open(path))
            q,=[s for s in z['properties']['products']['oaf'] if s['code']==event and
                s['source']=='us' and s['updateTime']==t and s['status']=='UPDATE']
            index=q['indexTime']
            fore,hist=[base64.b64decode(q['contents'][k]['sha256'],validate=True).hex()
                       for k in ('forecast.json','forecast_data.json')]
        rows.append(dict(event=event,update_time=t,index_time=index,t0=int(r.t0),t1=int(r.t1),
                         week_utc=utc(r.t0),forecast_sha256=fore,data_sha256=hist,**urls(event,t,event)))
    write('unverified_leads.csv',rows)
if __name__=='__main__':
    files=manifest()
    historical(files)
    leads(files)
