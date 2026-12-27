"""All primary and secondary comparisons, including quiet weeks and unavailable cells."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from escalation.score import bootstrap
from .data import EV,LEVELS,save,load,check,eligibility,loss
from .evaluate import verify_predictions,verify,VERIFIED

def paired(y,p,ref,group):
    a,b=loss(y,p),loss(y,ref)
    delta=b-a
    _,idx=np.unique(group,return_inverse=True)
    k=np.bincount(idx,weights=delta).argmax()
    without=delta[idx!=k]
    possible=0<y.sum()<len(y)
    return dict(our_loss=a.mean(),ref_loss=b.mean(),gain_nats=delta.mean(),reduction_pct=100*delta.sum()/b.sum(),
      factor=b.sum()/a.sum(),two_classes=possible,improved_50x=possible and b.sum()>=50*a.sum(),
      gain_without_best_group=without.mean() if len(without) else None,hit_gain=delta[y==1].sum()/len(y),
      quiet_gain=delta[y==0].sum()/len(y),**bootstrap(group,a,b))
def panel(arm):
    f,p,y=[load(EV/(arm+suffix+'.csv')) for suffix in ('','_forecasts','_outcomes')]
    check(f.id.equals(p.id) and f.id.equals(y.id),'Forecast and target alignment')
    at=eligibility(f)
    if arm=='early':
        times=pd.to_datetime(f.ms_time,unit='ms',utc=True)
        group=(times.dt.year*4+times.dt.quarter).values
        main=f.segment.ne('prior').values
        subsets={'replication':main,'replication_disjoint':main&f.disjoint.values,
             'prior':~main,'prior_disjoint':~main&f.disjoint.values,'rep25':f.segment.eq('rep25').values,
             'rep26':f.segment.eq('rep26').values}
        names=['model','spatial','temporal','calibrated','parent']
    else:
        group=f.event.values
        subsets={'issued':np.ones(len(f),bool),'first_only':f['first'].values,'has_increment':f.lag.gt(0).values}
        names=['model','usgs','spatial','interval','cumulative','base']
    scores=[]; pairs=[]
    for subset,keep in subsets.items():
        for j,k in enumerate(LEVELS):
            tasks={'cross':at[:,j],'any':np.ones(len(f),bool)}
            if k==5: tasks['four_to_five']=at[:,j]&~at[:,0]
            for task,risk in tasks.items():
                use=keep&risk
                v=y['y'+str(k)].values[use]
                meta=dict(arm=arm,subset=subset,task=task,k=k,n=len(v),hits=int(v.sum()))
                if not len(v):
                    scores.append(dict(**meta,model='unavailable'))
                    continue
                pred=p['model'+str(k)].values[use]
                for name in names:
                    q=p[name+str(k)].values[use]
                    metrics=dict(expected=q.sum(),loss=loss(v,q).mean(),brier=np.mean((v-q)**2),
                                 mean_p=q.mean(),observed=v.mean())
                    if 0<v.sum()<len(v):
                        metrics.update(ap=average_precision_score(v,q),auroc=roc_auc_score(v,q))
                    scores.append(dict(**meta,model=name,**metrics))
                    if name!='model':
                        pairs.append(dict(**meta,reference=name,**paired(v,pred,q,group[use])))
    return scores,pairs
def run():
    verify_predictions()
    verify(VERIFIED)
    a,b=panel('early'); c,d=panel('late')
    save(EV/'scores.csv',pd.DataFrame(a+c))
    save(EV/'comparisons.csv',pd.DataFrame(b+d))
if __name__=='__main__': run()
