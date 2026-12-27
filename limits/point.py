"""Block-causal intensity stacking. Never opens official evaluation data."""
from importlib import import_module
import numpy as np
import pandas as pd
from seven.io import DEV as SOURCE,table,NAMES,CUTS,calendar,day,sha
from .data import DEV,load,save,check
from .optimize import solve,log_rate_loss

POOL=['v3','calibrated']+[f'p{i:02d}' for i in range(1,7)]
def context(t,m,start,cut,k,training):
    left,right=np.searchsorted(t,[start-730,start])
    age=start-t[left:right]
    mag=m[left:right]
    check((age>0).all(),'Time cutoff')
    def cap(a):
        return (14+np.sum(a<cut+.5))/(20+len(a))
    recent=mag[age<=90]
    earlier=mag[age>90]
    small=mag[age<=30]
    big=mag[age<=365]
    ix=np.rint((big-cut)*10).astype(int)
    modal=np.bincount(ix[(ix>=0)&(ix<=15)],minlength=16).argmax()
    before=age[mag>=k]
    dry=1-len(np.unique(np.ceil(before[before<=360]/30)))/12.
    return dict(cut=cut,target=k,past=training[0],rate=training[1],
                small30=len(small),small365=len(big),high30=int((small>=cut+.5).sum()),
                high365=int((big>=cut+.5).sum()),quiet=before.min(initial=730.),
                shift=cap(recent)-cap(earlier),mode=cut+.1*modal,
                lastmax=small.max(initial=0.),dry=dry)

def design(hist,ctx):
    rates=[(1.,0.),(0.,1.)]
    for name in POOL[2:]:
        fn=import_module('limits.'+name).predict
        rates.append(fn({k:np.array(v,dtype=float) for k,v in hist.items()},ctx.copy()))
    X=np.asarray(rates,dtype=float)
    check(X.shape==(len(POOL),2) and np.isfinite(X).all() and np.min(X)>=0 and
          np.all(X.sum(1)>=.4-1e-12) and np.all(X.sum(1)<=1.8+1e-12),'Invalid mixture')
    return X

def replay(name,k,blocks,targets,raw,training):
    parts={n:b.sort_values('block').reset_index(drop=True) for n,b in blocks.groupby('model')}
    base=parts['v3']
    c=parts['calibrated']
    std=parts['etas']
    check(np.array_equal(base.block,np.arange(len(base))) and
          np.array_equal(base.end.values[:-1],base.start.values[1:]),'Clock')
    for alt in [c,std]:
        check(base[['block','start','end','n']].equals(alt[['block','start','end','n']]),'Grid')
    check(len(targets)==base.n.sum(),'Target count')
    hist={key:[] for key in ('n','v','e','standard','dv','days')}
    rows=[];program=[]
    cost=np.zeros(len(POOL))
    anchor=np.eye(1,len(POOL))[0]
    previous=anchor.copy()
    for i,start in enumerate(base.start):
        # Optimize and commit the two coefficients before accessing this block's counts,
        # forecast intensities, exposures, or target reports.
        past=np.vstack(program) if program else np.empty((0,len(POOL)))
        objective=log_rate_loss(past,cost,.015,anchor,max(len(past),30))
        w,trace=solve(objective,previous,tol=1e-8)
        previous=w
        ctx=context(raw.t.values,raw.m.values,start,CUTS[name]/10,k,training)
        X=design(hist,ctx)
        a,b=w@X
        v,e,s=base.iloc[i],c.iloc[i],std.iloc[i]
        obs=targets[targets.block==i]
        check(len(obs)==v.n==e.n and (obs.t>=start).all() and (obs.t<v.end).all(),'Block identity')
        intensity=obs[['v3','calibrated']].values
        check((intensity>0).all(),'Unexpected zero')
        check(np.allclose(np.log(intensity).sum(0),[v.reward,e.reward],rtol=1e-8,atol=1e-8),'Rewards')
        # Relative intensity keeps the log score well conditioned, with identical derivatives.
        rates=(intensity/intensity[:,[0]])@X.T
        program.append(rates)
        charge=X@np.array([v.expected,e.expected])
        cost+=charge
        old=v.reward-v.expected
        ref=e.reward-e.expected
        prediction=a*v.expected+b*e.expected
        reward=np.log(intensity@np.array([a,b])).sum()
        check(np.isclose(old+np.log(rates@w).sum()+v.expected-prediction,reward-prediction),'Identity')
        rows.append(dict(catalog=name,target=k,block=i,start=start,end=v.end,
            history_blocks=i,history_n=len(past),n=v.n,coef_v3=a,coef_calibrated=b,
            v3=v.expected,calibrated=e.expected,expected=prediction,v3_score=old,calibrated_score=ref,
            score=reward-prediction,delta_v3=reward-prediction-old,delta_cal=reward-prediction-ref,
            stream1=reward-a*v.expected_1-b*e.expected_1,stream2=reward-a*v.expected_2-b*e.expected_2,
            gain1=reward-v.reward+(1-a)*v.expected_1-b*e.expected_1,
            gain2=reward-v.reward+(1-a)*v.expected_2-b*e.expected_2,
            gap=trace[-1][1],steps=len(trace)-1,**{'w_'+z:wt for z,wt in zip(POOL,w)}))
        for key,value in zip(hist,[v.n,v.expected,e.expected,s.expected,old-ref,v.end-start]):hist[key].append(value)
    return pd.DataFrame(rows)

def run():
    blocks=load(SOURCE/'blocks.csv');t=load(SOURCE/'targets.csv')
    check(blocks.period.eq('val').all() and t.period.eq('val').all(),'Development only')
    results=[];metrics=[]
    for name in NAMES:
        raw=table(name,CUTS[name],'development')
        start=day(name,calendar(name)[1]);end=day(name,calendar(name)[2])
        for k in [3,4]:
            use=lambda d:d[d.catalog.eq(name)&d.target.eq(k)&d.cut.eq(CUTS[name]/10)]
            y=raw[(raw.t>=start)&(raw.t<end)&(raw.m>=k)]
            check(use(blocks).start.min()==end and use(blocks).end.max()==day(name,calendar(name)[3]),'Split')
            tab=replay(name,k,use(blocks),use(t),raw,(len(y),len(y)*30/(end-start)))
            results.append(tab)
            quiet=tab.n.eq(0)
            delta=tab.delta_v3.sum()
            metrics.append(dict(catalog=name,target=k,n=tab.n.sum(),blocks=len(tab),quiet=quiet.sum(),
                expected=tab.expected.sum(),v3=tab.v3.sum(),calibrated=tab.calibrated.sum(),
                total_gain=delta,quiet_gain=tab.delta_v3[quiet].sum(),active_gain=tab.delta_v3[~quiet].sum(),
                vs_v3=np.exp(delta/tab.n.sum()) if tab.n.sum() else None,
                vs_calibrated=np.exp(tab.delta_cal.sum()/tab.n.sum()) if tab.n.sum() else None,
                gain1=tab.gain1.sum(),gain2=tab.gain2.sum(),max_gap=tab.gap.max(),iterations=tab.steps.sum()))
    save(DEV/'point_path.csv',pd.concat(results,ignore_index=True))
    save(DEV/'point_scores.csv',pd.DataFrame(metrics))
    print('Development windows',sum(map(len,results)),flush=True)
if __name__=='__main__':run()
