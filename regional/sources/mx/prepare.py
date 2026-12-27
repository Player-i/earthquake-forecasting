"""Build SSN Mexico data from the public pinned snapshot, with its original UTC fields."""
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
from urllib.request import urlopen
BASE=Path(__file__).resolve().parent
URL="https://raw.githubusercontent.com/lapanquecita/sismos/ff4e68923255dde312d59795f24d3be6adde9e30/data.csv"
PIN="121e65756664fdbdacb7f8fb491ec90a70d8bc46f39e8d05b9e9eac18846e697"
def main():
    p=BASE/'data.csv'
    if not p.exists(): p.write_bytes(urlopen(URL,timeout=90).read())
    if sha256(p.read_bytes()).hexdigest()!=PIN: raise ValueError('SSN pin')
    x=pd.read_csv(p,low_memory=False)
    x=x[x['Fecha UTC']>='2000-01-01'].copy()
    x['id']='ssn:'+pd.Series(x.index+2,index=x.index).astype(str)
    dt=pd.to_datetime(x['Fecha UTC']+' '+x['Hora UTC'],format='mixed',utc=True)
    x['mag']=pd.to_numeric(x.Magnitud,errors='coerce')
    x['t']=dt.astype('datetime64[ms, UTC]').astype('int64')
    x=x.rename(columns=dict(Latitud='lat',Longitud='lon',Profundidad='depth'))
    explosions=x['Referencia de localizacion'].str.contains('EXPLOS|BARRENO|CANTERA',case=False,na=False)
    mask=x.Estatus.isin(['revisado','verificado'])&x.depth.between(-5,700)&x.mag.ge(2.95)&~explosions
    assert x.t.notna().all()
    print('Total rows from 2000',len(x),'unknown mag',x.mag.isna().sum())
    for key,start,end in [('train','2000-01-01','2017-01-01'),('test','2017-01-01','2025-09-01')]:
        frame=x.loc[mask & (dt>=start) & (dt<end),['id','t','lat','lon','depth','mag']].copy()
        frame=frame.sort_values(['t','id'],ignore_index=True)
        assert frame.id.is_unique and frame.notna().all().all()
        dates=pd.to_datetime(frame.t,unit='ms').dt.to_period('M')
        assert sorted(dates.unique())==list(pd.period_range(start,end,freq='M')[:-1])
        p=BASE/(key+'.parquet')
        frame.to_parquet(p,index=False)
        print(key,len(frame),sha256(p.read_bytes()).hexdigest())
if __name__=='__main__': main()
