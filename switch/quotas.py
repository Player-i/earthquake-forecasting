"""Prespecified ranking diagnostics after scoring only. Use the released projection. No fitting, probability changes or selection."""
import csv
from pathlib import Path
import math
from itertools import groupby
from operator import itemgetter
ROOT=Path(__file__).resolve().parent.parent/'results'/'switch'/'evaluation'
models=('model','prior','fixed','history','regional','temporal','calibrated','context','matched','spatial','global_etas','global_blend','generic_rj','bayes_rj')
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def stats(rows):
    # descending risk groups, split ties proportionately at the workload cutoff
    p=sum(x[1] for x in rows)
    ranked=sorted(rows,reverse=True)
    pair_count=p*(len(ranked)-p)
    top={pct:0. for pct in (1,5,10)}
    count=hits=correct=0
    for _,group in groupby(ranked,key=itemgetter(0)):
        g=list(group)
        s=sum(x[1] for x in g)
        correct+=(hits+s*.5)*(len(g)-s)
        for pct in top:
            slots=math.ceil(pct*len(rows)/100)
            top[pct]+=s*max(0,min(len(g),slots-count))/len(g)
        hits+=s
        count+=len(g)
    return correct,pair_count,top
def run():
    with (ROOT/'anonymous.csv').open() as f: allrows=list(csv.DictReader(f))
    nets=sorted({r['region'] for r in allrows})
    influence=[];ranks=[];details=[]
    for k in '456':
        risk=[r for r in allrows if r['below'+k]=='True']
        if not 0<sum(int(r['y'+k]) for r in risk)<len(risk):continue
        for omitted in ['none']+nets:
            kept=[r for r in risk if r['region']!=omitted]
            y=[int(r['y'+k]) for r in kept]
            losses={}
            for model in models:
                prob=[max(1e-6,min(1-1e-6,float(r[model+k]))) for r in kept]
                losses[model]=sum(-math.log(p) if a else -math.log1p(-p) for p,a in zip(prob,y))/len(y)
                influence.append(dict(k=k,omitted=omitted,n=len(kept),hits=sum(y),model=model,
                    loss=losses[model],reduction_pct=100*(1-losses['model']/losses[model])))
                if omitted!='none': continue
                by_net={net:[] for net in nets}
                for p,a,r in zip(prob,y,kept): by_net[r['region']].append((p,a))
                for net,group in by_net.items():
                    if not group:continue
                    wins,den,hi=stats(group)
                    total=sum(a for p,a in group)
                    for pct in (1,5,10):
                        n=math.ceil(pct*len(group)/100)
                        details.append(dict(k=k,model=model,region=net,top_pct=pct,reviewed=n,total_events=total,
                            events_in_top=hi[pct],precision=hi[pct]/n,recall=hi[pct]/total if total else None,
                            auc=wins/den if den else None))
                for split,groups in [('pooled',[list(zip(prob,y))]),('within_network',list(by_net.values()))]:
                    ss=[stats(group) for group in groups]
                    for pct in (1,5,10):
                        n=sum(math.ceil(pct*len(group)/100) for group in groups)
                        hits=sum(s[2][pct] for s in ss)
                        ranks.append(dict(k=k,model=model,ranking=split,auc=sum(s[0] for s in ss)/sum(s[1] for s in ss) if sum(s[1] for s in ss) else '',
                        top_pct=pct,reviewed=n,total_events=sum(y),events_in_top=hits,precision=hits/n,recall=hits/sum(y)))
    save('exploratory_omissions',influence)
    save('ranking',ranks)
    save('population_quotas',details)
if __name__=='__main__':run()
