"""Export predicted probabilities and binary targets without source event records."""
from .data import EV,LEVELS,load,save,check,eligibility,pd,np
from .evaluate import VERIFY,FREEZE
from .search import verify,verify_model

def export():
    verify_model()
    verify(FREEZE)
    verify(VERIFY)
    f=load(EV/'issues.csv')
    y=load(EV/'outcomes.csv')
    p=load(EV/'forecasts.csv')
    check(f.id.equals(y.id) and f.id.equals(p.id),'Order')
    v=f[['region','disjoint']].copy()
    v['single']=f.n3.eq(1)
    v['quarter']=pd.to_datetime(f.ms_time,unit='ms').dt.to_period('Q').astype(str)
    v[['below4','below5','below6']]=eligibility(f)
    a=v.join(p.drop(columns='id')).join(y.drop(columns='id'))
    a=a.iloc[np.random.default_rng(234).permutation(len(a))].reset_index(drop=True)
    a.insert(0,'case',np.arange(1,len(a)+1))
    save(EV/'anonymous.csv',a)
if __name__=='__main__': export()
