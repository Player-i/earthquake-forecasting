"""Additional fixed sensitivity, specified after ETAS diagnostics but before global labels."""
import json,sys
import numpy as np
import pandas as pd
from oaf import transfer
from .catalog import ROOT,HERE,OUT,load,save,check,sha,DAY
from . import search

def calculate(r,h):
    """Pure radial isotropic SCEDC ETAS. No learned parameters or verification inputs."""
    t=np.r_[0.,h.ms.to_numpy()/DAY]
    m=np.r_[r.mag,h.mag.to_numpy()]
    # Any rotation of a given source about the center gives the same disk
    # integral. Use a common azimuth when evaluating the angular quadrature.
    x=np.r_[0.,h.r.to_numpy()*r.radius]
    y=np.zeros(len(x))
    b=transfer.base(r,t,x,y,m)
    edges=np.r_[np.linspace(2,r.start,6,endpoint=False),np.linspace(r.start,r.start+7,57)]
    hit=transfer.branch(b,r,edges,6)
    direct=(np.diff(b.I(edges[:,None]-t),axis=0)*b.ASR).sum(axis=1)+np.diff(edges)*b.bg_day_R
    ones=np.ones(len(direct))
    return transfer.forecast(direct[None,:],hit,ones,ones)[0][1]

def freeze():
    search.verify_weights()
    search.verify('freeze.json')
    x=load('test.csv')
    x=x.assign(reg_lat=x.lat,reg_lon=x.lon)
    h=load('test_history.csv').query('mag>=2.95').groupby('id')
    check(transfer.FIT['end']=='2014-01-01','Changed fit')
    pred=[calculate(r,h.get_group(r.id)) for r in x.itertuples()]
    save('spatial.csv',pd.DataFrame(dict(id=x.id,spatial=pred)))
    paths=[OUT/'freeze.json',OUT/'spatial.csv',HERE/'spatial.py',ROOT/'oaf/transfer.py',
           ROOT/'stockman/panel.py',ROOT/'results/stockman/fits/30_2014.json']
    save('supplement.json',dict(hashes=search.pins(paths),classification='Added sensitivity. No selection.',
        reason='The refitted temporal ETAS magnitude effect reached its lower bound.',
        contrast='A vs frozen spatial ETAS. Also A vs fixed Omori. Both use identical target weeks.'))
    print('Sensitivity digest',sha(OUT/'supplement.json'))

def score(pin):
    check(sha(OUT/'supplement.json')==pin,'Supplement changed')
    search.verify('supplement.json')
    search.verify('freeze.json')
    from .evaluate import summarise
    f=load('forecasts.csv')
    z=load('spatial.csv')
    y=load('labels.csv')
    check(f.id.equals(z.id) and f.id.equals(y.id),'Misaligned reference')
    rows=[]
    for name,ref in [('spatial',z.spatial),('omori',f.K_base)]:
        rows.append(dict(model='A',ref=name,**summarise(y.y.values,f.A.values,ref.values,
                        pd.to_datetime(f.ms_time,unit='ms').dt.to_period('Q'))))
    save('extra.csv',pd.DataFrame(rows))
    print(pd.DataFrame(rows).round(5).to_string(index=False))

if __name__=='__main__':
    if len(sys.argv)==1: freeze()
    else: score(sys.argv[1])
