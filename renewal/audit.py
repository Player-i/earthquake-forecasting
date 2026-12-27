"""Standard-library replay of eligibility, locks, selection and paired point estimates."""
from math import isclose,log,log1p,fsum
from escalation.audit import check_dev,read,digest,require,ROOT
DEV=ROOT/'results/renewal/dev'
EV=DEV.parent/'evaluation'
def training():
    check_dev()
    plan=digest(DEV/'plan.json')
    selection=digest(DEV/'selection.json')
    trials=read(DEV/'rounds.csv')
    for arm,target in selection['weights'].items():
        weights={'base':1.}
        for name in plan['rounds']:
            rows=[r for r in trials if r['proposal']==name and r['arm']==arm]
            require(len(rows)==3,'Weight grid')
            good=[r for r in rows if r['ok']=='True']
            kept=[r for r in rows if r['chosen']=='True']
            if not good: require(not kept,'Promotion')
            else:
                require(kept==[max(good,key=lambda r:float(r['gain']))],'Wrong step')
                step=float(kept[0]['step'])
                weights={k:v*(1-step) for k,v in weights.items()}
                weights[name]=step
        require(weights==target,'Weights')
    print('Verified renewal development files and promotion decisions.')
def assessment():
    digest(EV/'forecast_lock.json')
    digest(EV/'verification.json')
    scores=read(EV/'scores.csv')
    losses={}
    for arm in ('early','late'):
        f,p,y=[read(EV/f'{arm}{s}.csv') for s in ('','_forecasts','_outcomes')]
        require(len(f)==len(p)==len(y)==len({r['id'] for r in f}),'Uniqueness')
        times={}; masks=[]
        for a,b,c in zip(f,p,y):
            require(a['id']==b['id']==c['id'],'ID mismatch')
            require(int(a['t0'])-int(a['cat_end']) in range(1,3600001)
                    and int(a['t1'])-int(a['t0'])==604800000,'Week')
            require(1>=float(b['model4'])>=float(b['model5'])>=float(b['model6'])>=0,'Nesting')
            if arm=='late':
                require(int(a['index_time'])<int(a['t0']),'Publication')
                require((a['event'] not in times)==(a['first']=='True'),'First issue')
                require(times.get(a['event'],0)<=int(a['t0']),'Repeated target')
                times[a['event']]=int(a['t1'])
                for k in '456': require(float(b['usgs'+k])==float(a['p'+k]),'USGS risk')
                use={'issued'}
                if a['first']=='True': use.add('first_only')
                if float(a['lag'])>0: use.add('has_increment')
            else:
                block='prior' if a['segment']=='prior' else 'replication'
                use={block,a['segment']}
                if a['disjoint']=='True': use.add(block+'_disjoint')
            masks.append(use)
        for s in scores:
            if s['arm']!=arm: continue
            k=s['k']
            def below(row,j):
                return float(row['mag'])<int(j)-.05 and int(row['n'+j])==0
            keep=[i for i,r in enumerate(f) if s['subset'] in masks[i] and
               (s['task']=='any' or (below(r,k) and (s['task']=='cross' or not below(r,'4'))))]
            require(len(keep)==int(s['n']),'Risk set')
            if not keep: continue
            actual=[int(y[i]['y'+k]) for i in keep]
            pred=[float(p[i][s['model']+k]) for i in keep]
            q=[min(max(v,1.e-6),1-1.e-6) for v in pred]
            mean=fsum(-log(v) if hit else -log1p(-v) for hit,v in zip(actual,q))/len(keep)
            bs=fsum((v-hit)**2 for hit,v in zip(actual,pred))/len(keep)
            require(sum(actual)==int(s['hits']) and isclose(mean,float(s['loss']),rel_tol=1e-10)
                    and isclose(bs,float(s['brier']),rel_tol=1e-10)
                    and isclose(fsum(pred),float(s['expected']),rel_tol=1e-10),'Score')
            losses[arm,s['subset'],s['task'],k,s['model']]=mean
    pairs=read(EV/'comparisons.csv')
    for row in pairs:
        key=row['arm'],row['subset'],row['task'],row['k']
        ratio=losses[key+(row['reference'],)]/losses[key+('model',)]
        require(isclose(ratio,float(row['factor']),rel_tol=1e-10),'Ratio')
    print('Confirmed',len(losses),'scores and',len(pairs),'paired loss ratios.')
if __name__=='__main__':
    training()
    if (EV/'verification.json').exists(): assessment()
