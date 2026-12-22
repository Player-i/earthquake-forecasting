"""Input split and integrity primitives. No calls to the upstream score loaders."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
HOME=Path(os.environ.get('QUAKE_WORKDIR',Path.home()/'quake-work'))
BASE=HOME/'seven'
REPO=HOME/'.cache/forecast_v4/npp_bench/repo'
OUT=ROOT/'results/seven'
DEV=OUT/'dev'
EVAL=OUT/'evaluation'
REV='26d18048e1ca8ff2b02c7016b993de48ed0760f5'
CAL={'ComCat_25':1998,'SCEDC_20':2005,'SCEDC_25':2005,'SCEDC_30':2005,'WHITE_06':2014,'SanJac_10':2014,'SaltonSea_10':2014}
NAMES=list(CAL)
CUTS={n:int(n.split('_')[-1]) for n in NAMES}
TASKS=[(n,c) for n in NAMES for c in sorted({CUTS[n],30})]
def need(ok,msg):
    if not ok: raise ValueError(str(msg))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    if isinstance(x,pd.DataFrame): raw=x.to_csv(index=False).encode()
    elif isinstance(x,bytes): raw=x
    else: raw=(json.dumps(x,indent=2,allow_nan=False)+'\n').encode()
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        with p.open('xb') as fp: fp.write(raw)
    need(p.read_bytes()==raw,'Immutable file mismatch '+str(p))
def meta(p): return json.loads(p.read_bytes())
def paths(name):
    return BASE/'development'/name
def cfg(name):
    return meta(paths(name)/'config.json')
def day(name,s):
    return float((pd.Timestamp(s)-pd.Timestamp(cfg(name)['auxiliary_start']))/pd.Timedelta(days=1))
def calendar(name):
    c=cfg(name)
    return [c['auxiliary_start'][:10],c['timewindow_start'][:10],f'{CAL[name]}-01-01',c['timewindow_end'][:10],c['testwindow_end'][:10]]
def table(name,c,part):
    need(part in ['development','held'],'Bad split')
    p=BASE/part/name/'events.csv'
    if part=='development':
        need(sha(p)==meta(DEV/'inputs.json')[name]['sha256'],'Development drift')
    x=pd.read_csv(p,dtype={'eid':str},float_precision='round_trip')
    x=x[x.m>=c/10].reset_index(drop=True)
    start,end=calendar(name)[3:]
    lo,hi=(0,day(name,start)) if part=='development' else (day(name,start),day(name,end))
    need(x.eid.is_unique and x.t.is_monotonic_increasing and x.t.ge(lo).all() and x.t.lt(hi).all(),'Clock or IDs')
    return x
def key(n,c,period):return f'{n}_{c}_{period}'
