"""Recompute losses, sample sizes, selection lineage and forecast locks with standard Python."""
from pathlib import Path
import csv,math,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
DEV=ROOT/'results/escalation/dev'
EV=DEV.parent/'evaluation'
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def require(ok,what):
    if not ok: raise ValueError(what)
def digest(path):
    data=json.loads(path.read_text())
    for name,wanted in data['hashes'].items():
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==wanted,name)
    return data
def check_dev():
    plan=digest(DEV/'plan.json')
    lock=digest(DEV/'selection.json')
    trials=read(DEV/'rounds.csv')
    for arm,goal in lock['weights'].items():
        weights={'base':1.}
        for name in plan['rounds']:
            opts=[r for r in trials if r['arm']==arm and r['proposal']==name]
            require(len(opts)==3,'Step grid')
            eligible=[r for r in opts if r['eligible']=='True']
            chosen=[r for r in opts if r['chosen']=='True']
            if eligible:
                require(chosen==[max(eligible,key=lambda o:float(o['gain']))],'Step selection')
                step=float(chosen[0]['step'])
                weights={k:v*(1-step) for k,v in weights.items()}
                weights[name]=step
            else:
                require(not chosen,'Invalid promotion')
        require(goal==weights,arm+' mixture')
    print('Verified development locks and both mixture paths.')
def check_eval():
    digest(EV/'prediction_lock.json')
    digest(EV/'verification.json')
    scores=read(EV/'scores.csv')
    older={r['id'] for r in read(EV/'previous_geometry.csv')}
    train=read(DEV/'train.csv')
    seen={r['id'] for r in train}
    latest=max(int(r['t1']) for r in train)
    details={}
    for panel in ('global','issued'):
        frame,pred,y=[read(EV/(panel+n+'.csv')) for n in ('','_forecasts','_outcomes')]
        require(len(frame)==len(pred)==len(y),'Lengths')
        require(min(int(r['ms_time']) for r in frame)>latest,'Calendar')
        for r,a,b in zip(frame,pred,y):
            i=r['id']
            require(i==a['id']==b['id'] and i not in seen,'ID order')
            require(panel=='issued' or i not in older,'Previous seed')
            seen.add(i)
            require(int(r['cat_end'])<=int(r['t0'])==int(r['t1'])-604800000,'Week')
            for k in '456':
                if panel=='issued':
                    require(float(r['p'+k])==float(a['usgs'+k]),'Agency forecast')
            require(1>=float(a['model4'])>=float(a['model5'])>=float(a['model6'])>=0,'Forecast order')
            require(1>=int(b['y4'])>=int(b['y5'])>=int(b['y6'])>=0,'Label order')
        latest=max(int(r['t1']) for r in frame)
        for s in scores:
            if s['panel']!=panel: continue
            k=s['k']
            keep=[j for j,r in enumerate(frame) if (s['subset']=='main' or r.get('segment')==s['subset']
                or (s['subset']=='disjoint' and r.get('disjoint')=='True')) and
                (s['task']=='any' or (float(r['mag'])<int(k)-.05 and int(r['n'+k])==0))]
            require(len(keep)==int(s['n']),'Risk set')
            if not keep: continue
            obs=[int(y[j]['y'+k]) for j in keep]
            p=[float(pred[j][s['model']+k]) for j in keep]
            require(sum(obs)==int(s['hits']),'Hits')
            clipped=[min(max(v,1e-6),1-1e-6) for v in p]
            loss=math.fsum(-math.log(v) if hit else -math.log1p(-v) for v,hit in zip(clipped,obs))/len(p)
            brier=math.fsum((v-hit)**2 for v,hit in zip(p,obs))/len(p)
            for a,b in [(loss,s['loss']),(math.fsum(p),s['expected']),(brier,s['brier'])]:
                require(math.isclose(a,float(b),rel_tol=1e-11,abs_tol=1e-12),'Score')
            details[panel,s['subset'],s['task'],k,s['model']]=loss
    for r in read(EV/'comparisons.csv'):
        key=r['panel'],r['subset'],r['task'],r['k']
        ratio=details[key+(r['reference'],)]/details[key+('model',)]
        require(math.isclose(ratio,float(r['factor']),rel_tol=1e-11),'Loss ratio')
    print('Verified evaluation locks, issue alignment, eligibility,',len(details),'scores and all loss ratios.')
if __name__=='__main__':
    check_dev()
    if (EV/'verification.json').exists(): check_eval()
