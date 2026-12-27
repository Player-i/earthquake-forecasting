"""Prespecified paired scores. One area-quarter draw per block, including zero-hit blocks."""
import sys,numpy as np,pandas as pd
from pulse.rank import pair_matrix,quadratic
from pulse.quotas import stats as quota
from .data import EVAL,verify,load,save,check
DRAWS=20000
def summary(p):
    return dict(estimate=float(p[0]),low=float(p[1]),high=float(p[2]),adjusted_low=float(p[3]),adjusted_high=float(p[4]))
def quant(v):return np.percentile(v,[2.5,97.5,1.25,98.75])
def compare(d,names,tag,subset):
    scores=[];changes=[]
    y=d.y.values.astype(bool)
    g=d.region.values
    p=d[names].values
    check(np.isfinite(p).all() and (p>0).all() and (p<1).all(),'Probability')
    L=-np.log(np.where(y[:,None],p,1-p))
    def groups(index):
        _,b=np.unique(index,return_inverse=True)
        n=1+b.max()
        sums=np.array([np.bincount(b,weights=l) for l in L.T]).T
        w=np.random.default_rng(72601).multinomial(n,np.ones(n)/n,size=DRAWS)
        ll=w@sums
        return b,100*(1-ll/ll[:,[0]])
    blocks,vals=groups(d.region+d.quarter)
    _,calendar=groups(d.quarter)
    tot,num=pair_matrix(y,g,blocks,p)
    pairs=tot.sum()
    if pairs:
        rng=np.random.default_rng(31107)
        weights=np.zeros((DRAWS,tot.shape[0]))
        for place in np.unique(g):
            ii=np.unique(blocks[g==place])
            weights[:,ii]=rng.multinomial(len(ii),np.ones(len(ii))/len(ii),size=DRAWS)
        denom=quadratic(weights,tot)
        ok=denom>0
    meta=dict(stage=tag,subset=subset,n=len(d),hits=y.sum(),quarters=len(np.unique(blocks)))
    for j,m in enumerate(names):
        hits=0;slots=0
        for place in np.unique(g):
            use=g==place
            hits+=quota(list(zip(p[use,j],y[use].astype(int))))[2][10]
            slots+=int(np.ceil(use.sum()/10))
        auc=num[j].sum()/pairs if pairs else None
        scores.append(dict(**meta,model=m,expected=p[:,j].sum(),loss=L[:,j].mean(),
               brier=np.mean((p[:,j]-y)**2),hit_loss=L[y,j].sum(),negative_loss=L[~y,j].sum(),
               auc=auc,pairs=int(pairs),slots=slots,top_hits=hits))
        if j:
            for metric,draw,point in [
                ('loss_reduction_pct',vals[:,j],100*(1-L[:,j].sum()/L[:,0].sum())),
                ('calendar_reduction_pct',calendar[:,j],100*(1-L[:,j].sum()/L[:,0].sum()))]:
                changes.append(dict(**meta,model=m,metric=metric,draws=len(draw),**summary([point,*quant(draw)])))
            if pairs:
                diff=num[j]-num[0]
                draw=quadratic(weights,diff)[ok]/denom[ok]
                changes.append(dict(**meta,model=m,metric='auc_change',draws=len(draw),
                                    **summary([diff.sum()/pairs,*quant(draw)])))
    return scores,changes
def run(tag):
    root=EVAL/tag
    verify(root/'predictions.json');verify(root/'labels.json')
    d=load(root/'anonymous.csv')
    names=['base','chain']+(['candidate'] if tag=='transfer' else [])
    scores=[];effects=[]
    for label,sub in [('pooled',d),('disjoint',d[d.disjoint]),('single',d[d.single]),('multiple',d[~d.single]),*d.groupby('region')]:
        if not len(sub):continue
        a,b=compare(sub,names,tag,label)
        scores.extend(a);effects.extend(b)
    for n,rows in [('scores',scores),('effects',effects)]:save(root/(n+'.csv'),pd.DataFrame(rows))
    print(pd.DataFrame(scores).head(len(names)*2).round(6).to_string(index=False))
if __name__=='__main__':run(sys.argv[1])
