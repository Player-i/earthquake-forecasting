"""Frozen primary model. Load only the development files, then forecast new 48-hour histories."""
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
from . import etas, search, features, physics, r01, r03
from .catalog import OUT,DAY,HOUR,load,sha,check,epoch

DIGEST='f31e61ad58ae6330879797cccf8727aa8359acb55eaf38a4d52409e1d6976de2'
MAIN=['id','ms_time','mag','depth']
EVENT=['id','ms','mag','r']

def forecast(main,history):
    """Mainshock epoch in ms. In-circle aftershock offsets in ms and normalized distance r."""
    check(sha(OUT/'weights.json')==DIGEST,'Bad weights digest')
    weights=search.verify_weights()['weights']['A']
    check({k:v for k,v in weights.items() if v}==dict(base=.125,r01=.375,r03=.5),'Unexpected model')
    check(list(main)==MAIN and list(history)==EVENT,'Expected strictly issue-only headers')
    m=main.reset_index(drop=True)
    h=history.reset_index(drop=True)
    check(len(m)>0 and m.id.is_unique and set(m.id)==set(h.id) and
          not m.isna().any().any() and not h.isna().any().any() and
          m.mag.between(3.95,10).all() and m.depth.between(-5,700).all() and
          m.ms_time.ge(epoch(2017)).all() and m.ms_time.mod(1).eq(0).all() and
          h.ms.mod(1).eq(0).all() and h.ms.between(1,2*DAY).all() and
          h.mag.between(2.95,10).all() and h.r.between(0,1).all(),'Invalid issue or late event')
    x=load('train.csv')
    check(not set(x.id)&set(m.id),'Reused mainshock')
    t=features.build('train')['A']
    labels=x.y.to_numpy(float)
    info=json.loads((OUT/'fit_A.json').read_text())[str(physics.FINAL)]['info']
    parts=h.groupby('id',sort=False)
    cases=[]; terms=[]
    for r in m.itertuples():
        times,mag,radial=parts.get_group(r.id)[['ms','mag','r']].to_numpy().T
        t0=((r.ms_time+2*DAY)//HOUR+1)*HOUR
        start=(t0-r.ms_time)/DAY
        s=times/DAY
        cases.append(dict(mag=r.mag,start=start,obs=np.column_stack([s,mag])))
        terms.append(dict(mag=r.mag,start=start,depth=r.depth,age=2.,radius=max(10.,10.**(-2.44+.59*r.mag)),
                 **{f'n{k}':int((mag>=k-.05).sum()) for k in range(3,8)},cut=2.95,n=len(mag),
                 recent=np.exp((s-2)/.25).sum(),last6=(s>1.75).sum(),last=s.max(),maxmag=mag.max(),
                 energy=(10.**np.minimum(.7*(mag-4),3.)).sum(),radial=radial.mean(),outer=(radial>.5).mean(),
                 d1=(s<=1).sum(),d1_3=(s<=1).sum(),d1_4=((s<=1)&(mag>=3.95)).sum()))
    a=pd.DataFrame(terms)
    a['omori']=features.omori(a)
    raw=etas._predict(cases,2.95,info)
    p=.125*raw+.375*r01.predict(t,labels,a)+.5*r03.predict(t,labels,a)
    t0=((m.ms_time+2*DAY)//HOUR+1)*HOUR
    return pd.DataFrame(dict(id=m.id,t0=t0,t1=t0+7*DAY,etas=raw,m4_probability=p))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('mainshocks','history','output'): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    def read(p): return pd.read_csv(p,float_precision='round_trip',dtype={'id':str})
    forecast(read(args.mainshocks),read(args.history)).to_csv(args.output,index=False,mode='x')
