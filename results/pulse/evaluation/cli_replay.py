"""Optional end-to-end check. Requires the complete research project with raw inputs, run from project root."""
import sys
import numpy as np
import pandas as pd
from pulse.data import EV,NEW,LEVELS,load,raw
from pulse.evaluate import FREEZE,verify,verify_model
from pulse.predict import forecast
def run(prefix):
    verify_model()
    verify(FREEZE)
    f=load(EV/'issues.csv')
    p=load(EV/'forecasts.csv')
    b=pd.concat([raw(net,test).assign(region=net) for net in NEW for test in (False,True)],ignore_index=True)
    m=f[['id','ms_time','mag','depth','lat','lon','region']]
    b=b[['region','t','lat','lon','depth','mag']]
    if prefix:
        ii=f.groupby('region',sort=False).head(1).index.to_numpy()[::-1]
        stop=dict(zip(f.region.iloc[ii],f.cat_end.iloc[ii]))
        b=b[b.t<=b.region.map(stop)]
    else:
        ii=np.arange(len(f))
    v=forecast(m.iloc[ii].reset_index(drop=True),b)
    assert np.array_equal(v.t0.values,f.t0.values[ii])
    for col,name in [('p','model'),('etas','matched'),('lead','lead'),('joint','joint')]:
        got=v[[col+str(k) for k in LEVELS]].values
        target=p[[name+str(k) for k in LEVELS]].values[ii]
        print(name,len(ii),np.max(np.abs(got-target)),flush=True)
        assert np.allclose(got,target,rtol=1e-7,atol=1e-10)
if __name__=='__main__':run('--prefix' in sys.argv)
