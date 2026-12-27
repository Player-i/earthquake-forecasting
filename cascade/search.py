"""Nine blinded M5 proposals, fit entirely on pre-2017 predictions and labels."""
from importlib import import_module
import sys
import numpy as np
import pandas as pd
from pulse import forward as old
from limits.optimize import solve,certificate
from .data import (pulse,DEV,HERE,DAY,epoch,save,load,check,eligibility,hashes,verify)
from .frozen import rule,FIX
PLAN=DEV/'plan.json'
LOCK=DEV/'selection.json'
NAMES=('base','chain')+tuple(f'c{i:02d}' for i in range(1,10))
COLS="""base4 base5 base6 chain4 chain5 chain6 et4 et5 et6 net mag depth radius n3 n35 n4 n45 d1 last6
maxmag avgmag minmag sdmag last first peakday radial outer recent trendM decayErr growthErr jumpLate shiftLow
locTailB areaTailB locCapture areaCapture locDrift areaDrift locQuiet coreQuiet local3 local35 local4 local45 local5
wide3 wide4 wide5 locGap f07_immigrant_share f07_immigrant_offspring f07_seed_gen2_plus f07_seed_gen3_plus branch
daughter shellEarly shellLate shellMax""".split()+[s+str(j) for j in range(8) for s in ('tBin','peakBin')]
def plan():
    rule()
    check(not LOCK.exists(),'Frozen')
    files=[FIX,HERE/'PROTOCOL.md',HERE/'AGENT.md',DEV/'transfer_sources.json',
           pulse.DEV/'selection.json']+list(HERE.glob('*.py'))+list((HERE/'sources').rglob('*.py'))
    save(PLAN,dict(names=NAMES,hashes=hashes(files)))
def verify_model():
    rule()
    verify(PLAN)
    return verify(LOCK)
def data():
    f,x,y=old.samples()
    use=f.year.ge(old.YEARS[0]).values
    f=f[use].reset_index(drop=True);x=x[use].reset_index(drop=True);y=y[use]
    ok=eligibility(f)[:,1]
    banks=[]
    for arm in ['time','transfer']:
        z=x.copy()
        for n,pref in [('matched','base'),('f07','chain')]:
            p=load(pulse.DEV/'streams'/(n+'.csv'))
            check(p.id.equals(f.id),'Misalignment')
            z[[pref+str(j) for j in (4,5,6)]]=np.clip(p[[arm+str(j) for j in (4,5,6)]].values,1e-6,1-1e-6)
        banks.append(z.loc[ok,COLS].reset_index(drop=True))
    f=f[ok].reset_index(drop=True)
    check(f.t1.max()<=epoch(2017)-28*DAY and y[ok].shape==(len(f),3),'Chronology')
    return f,banks,y[ok]
def proposal(n,x,y,z,test=False):
    fn=import_module('cascade.'+n).predict
    def calc(a):
        v=np.asarray(fn(x.copy().reset_index(drop=True),y.copy(),a.copy().reset_index(drop=True)),float)
        check(v.shape==(len(a),) and np.isfinite(v).all() and v.min()>0 and v.max()<1,'Probability '+n)
        return v
    p=calc(z)
    if test:
        for idx in [np.array([0]),np.linspace(len(z)-1,0,9,dtype=int)]:
            check(np.allclose(calc(z.iloc[idx]),p[idx],atol=1e-9,rtol=1e-6),'Batch dependence '+n)
    return .5*(z.base5.values+np.clip(p,z.base6.values,z.base4.values))
def forward():
    verify(PLAN)
    f,banks,y=data()
    use=f.year.ge(2013).values
    for arm,x in zip(['time','transfer'],banks):
        bank=np.full((len(f),len(NAMES)),np.nan)
        bank[:,:2]=x[['base5','chain5']].values
        for year in range(2013,2017):
            before=f.t1.le(epoch(year)-28*DAY).values
            after=f.year.eq(year).values
            check(f.t1[before].max()+28*DAY<=f.ms_time[after].min(),'Embargo')
            for side in ([0,1] if arm=='transfer' else [None]):
                a,b=before,after
                if side is not None:
                    a=before&(x.net.values%2!=side)
                    b=after&(x.net.values%2==side)
                    check(set(x.net[a]).isdisjoint(x.net[b]),'Transfer')
                for i,n in enumerate(NAMES[2:],2):
                    bank[b,i]=proposal(n,x[a],y[a],x[b],year==2013)
        check(np.isfinite(bank[use]).all(),'Missing forecasts')
        table=pd.DataFrame(bank[use],columns=NAMES)
        save(DEV/(arm+'.csv'),f.loc[use,['id']].reset_index(drop=True).join(table))
        print(arm,len(table),flush=True)
def arrays():
    f,x,y=data()
    use=f.year.ge(2013).values
    f=f[use].reset_index(drop=True)
    y=y[use,1].astype(bool)
    banks=[]
    for arm in ['time','transfer']:
        t=load(DEV/(arm+'.csv'))
        check(t.id.equals(f.id),'Order')
        banks.append(t[list(NAMES)].values)
    fit=f.t1.le(epoch(2016)-28*DAY).values
    check(f.ms_time[f.year.eq(2016)].min()-f.t1[fit].max()>=28*DAY,'2016 gap')
    return f,y,banks,fit
def objective(y,banks):
    probs=[np.where(y[:,None],p,1-p) for p in banks]
    anchor=np.eye(1,probs[0].shape[1])[0]
    normal=[-np.log(p[:,0]).sum()*len(probs) for p in probs]
    def fun(w):
        d=w-anchor
        cost=.002*(d@d)
        grad=.004*d
        for pr,den in zip(probs,normal):
            q=np.maximum(1e-15,pr@w)
            cost-=np.log(q).sum()/den
            grad-=((1/q)@pr)/den
        return cost,grad
    return fun
def select():
    verify(PLAN);check(not LOCK.exists(),'Already selected')
    f,y,banks,fit=arrays()
    fun=objective(y[fit],[p[fit] for p in banks])
    rows=[];stats=[]
    state=np.array([1.])
    for i,n in enumerate(NAMES):
        def part(u):
            v,g=fun(np.pad(u,(0,len(NAMES)-len(u))))
            return v,g[:len(u)]
        w,hist=solve(part,state)
        rows.append(dict(added=n,steps=len(hist)-1,objective=hist[-1][0],gap=hist[-1][1],**dict(zip(NAMES,w))))
        state=np.r_[w,0.]
    for group,take in [('fit',fit),('diagnostic2016',f.year.eq(2016).values)]:
        for arm,p in zip(['time','transfer'],banks):
            for n,b in list(zip(NAMES,p.T))+[('candidate',p@w)]:
                L=-np.log(np.where(y,b,1-b))[take].mean()
                ref=-np.log(np.where(y,p[:,0],1-p[:,0]))[take].mean()
                stats.append(dict(split=group,arm=arm,name=n,n=take.sum(),hits=y[take].sum(),expected=b[take].sum(),loss=L,reduction_pct=100*(1-L/ref)))
    save(DEV/'path.csv',pd.DataFrame(rows))
    save(DEV/'metrics.csv',pd.DataFrame(stats))
    files=[PLAN]+[DEV/(k+'.csv') for k in ('time','transfer','path','metrics')]
    save(LOCK,dict(weights=dict(zip(NAMES,w)),hashes=hashes(files)))
    print('Objective',hist[-1],dict(zip(NAMES,w)),flush=True)
def audit():
    item=verify_model()
    f,y,banks,fit=arrays()
    fun=objective(y[fit],[p[fit] for p in banks])
    path=load(DEV/'path.csv')
    check(list(path.added)==list(NAMES),'Missing round')
    for i,row in path.iterrows():
        w=np.array([float(row[n] or 0.) for n in NAMES])
        v,g=fun(w)
        gap=certificate(w[:i+1],g[:i+1])
        check(w.min()>=0 and abs(w.sum()-1)<1e-12 and w[i+1:].sum()==0,'Simplex')
        check(abs(v-row.objective)<1.e-12 and abs(gap-row.gap)<1e-12 and gap<1.001e-8,'Gap')
        if i:check(v<=path.objective.iloc[i-1]+1e-12,'Search')
    check(item['weights']==dict(zip(NAMES,w)),'Lock')
    print('Verified',len(path),'development fits, gap',gap)
def issue(x):
    weights=verify_model()['weights']
    f,banks,y=data()
    x=x.loc[:,COLS].reset_index(drop=True)
    q=x.base5.values*weights['base']+x.chain5.values*weights['chain']
    for n in NAMES[2:]:
        if weights[n]>0:q+=weights[n]*proposal(n,banks[0],y,x)
    return q
if __name__=='__main__':{'plan':plan,'forward':forward,'select':select,'audit':audit}[sys.argv[1]]()
