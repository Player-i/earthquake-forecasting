"""Compare frozen M3+ forecasts using only caller-provided pre-issue histories."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from globalbench.predict import forecast as parent,MAIN,EVENT
from .common import DAY,check,weights
from .fields import join,INPUT
from .model import forecast

def predict(main,history,folder):
    weights()
    check(list(main)==MAIN+['lat','lon'] and list(history)==EVENT,'Unexpected columns')
    check(main.lat.between(-90,90).all() and main.lon.between(-180,180).all(),'Location')
    main=main.reset_index(drop=True)
    p=parent(main[MAIN],history)
    frame=main.assign(radius=np.maximum(10.,10**(-2.44+.59*main.mag)),cat_end=main.ms_time+2*DAY,
                      p=p.m4_probability,etas=p.etas)
    frame['n3']=main.id.map(history.groupby('id').size())
    frame['n4']=main.id.map(history.mag.ge(3.95).groupby(history.id).sum())
    fields,_=join(frame,folder)
    inputs=frame.merge(fields,on='id',validate='one_to_one')
    check(inputs.id.equals(main.id),'Order')
    out=forecast('A',inputs[INPUT+['etas']])
    return p.rename(columns={'m4_probability':'parent'}).assign(challenger=out.selected)

if __name__=='__main__':
    def read(p): return pd.read_csv(p,dtype={'id':str},float_precision='round_trip')
    predict(read(sys.argv[1]),read(sys.argv[2]),Path(sys.argv[3])).to_csv(sys.argv[4],index=False,mode='x')
