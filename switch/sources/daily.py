"""Acquire a distinct JMA provisional daily series at a fixed snapshot. No forecasting."""
import hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import pandas as pd

HERE=Path(__file__).resolve().parent
CACHE=HERE/'files'
COMMIT='965ad8bfc77b2ae583c8f02d7a7b519dbbe8da51'
BASE=f'https://raw.githubusercontent.com/u1oishi-hallows/quake-timeline/{COMMIT}/data/'
PIN='fa1e330e33a5030c1cc6e14d90617db4acfaae0b34b8dd51df9afe2b74ec4595'
def fetch(name,url,pin=None):
    path=CACHE/name
    for k in range(4):
        try:
            content=path.read_bytes() if path.exists() else urlopen(BASE+url,timeout=45).read()
            sig=hashlib.sha256(content).hexdigest()
            if pin is not None and pin!=sig:
                raise ValueError('Catalog digest mismatch '+name)
            if not path.exists():path.write_bytes(content)
            return path,sig
        except OSError:
            if k==3:raise
            time.sleep(2**k)
def acquire():
    CACHE.mkdir(exist_ok=True)
    manifest=json.loads(fetch('manifest.json','manifest.json',PIN)[0].read_text())
    dates=pd.date_range('2024-01-01','2026-11-30')
    assert all(manifest['days'][d]['src']=='P' for d in dates.strftime('%Y-%m-%d'))
    months=list(dates.strftime('%Y-%m').unique())
    hashes=HERE/'monthly.json'
    pins=json.loads(hashes.read_text()) if hashes.exists() else {}
    def grab(name):
        meta=manifest['months'][name]
        path,signature=fetch(name+'.csv',meta['file'],pins.get(name))
        assert path.stat().st_size==meta['bytes']
        x=pd.read_csv(path,usecols=['t','lat','lon','dep','mag','src'])
        assert len(x)==meta['rows'] and x.src.value_counts().to_dict()==meta['src']
        assert x.t.str.startswith(name+'-').all()
        # No supplementary intensity-selected reports. Omit missing depth or magnitude.
        z=x.loc[x.src.eq('P')&x.mag.ge(2.95)&x.dep.between(-5,700),['t','lat','lon','dep','mag']].copy()
        z['id']=[f'p:{name}:{k+2:06d}' for k in z.index]
        z['t']=(pd.to_datetime(z.t,format='ISO8601')-pd.Timedelta(hours=9)).dt.as_unit('ms').astype('int64')
        return signature,z.rename(columns={'dep':'depth'})
    with ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(grab,months))
    observed=dict(zip(months,(r[0] for r in results)))
    assert not pins or pins==observed
    if not pins:hashes.write_text(json.dumps(observed,indent=2)+'\n')
    c=pd.concat([r[1] for r in results],ignore_index=True)
    c=c.sort_values(['t','id'],ignore_index=True).drop_duplicates(['t','lat','lon','depth','mag'])
    assert c.id.is_unique and c.notna().all().all() and c.mag.lt(10).all()
    c[['id','t','lat','lon','depth','mag']].to_parquet(HERE/'provisional.parquet',index=False)
    print('Pinned provisional mirror',len(results),'months',len(dates),'days')
if __name__=='__main__':acquire()
