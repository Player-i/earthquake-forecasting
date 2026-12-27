"""Pre-issue group diagnostics. Never select a model using evaluation files."""
from .data import EV,save,check,load,pd,np,loss,eligibility
from .evaluate import VERIFY,FREEZE
from .search import verify_model,verify
def run():
    verify_model()
    verify(FREEZE)
    verify(VERIFY)
    f=load(EV/'issues.csv')
    p=load(EV/'forecasts.csv')
    z=load(EV/'regimes.csv')
    y=load(EV/'outcomes.csv')
    check(all(x.id.equals(f.id) for x in (p,z,y)),'Bad alignment')
    outputs=[]
    for j,k in enumerate('456'):
        below=eligibility(f)[:,j]
        for strat,label,cond in [('all','all',np.ones(len(z),bool)),('early','single',f.n3==1),
                     ('early','multiple',f.n3>1),('history','dry',z.locQuiet>=.75),
                     ('history','busy',z.locQuiet<.75),('low_report_shift','stable',z.locDrift.abs()<.10),
                     ('low_report_shift','changed',z.locDrift.abs()>=.10)]:
            use=cond&below
            if not use.any():continue
            hits=y['y'+k][use].values
            for model in ['model','prior','trigger','matched','history']:
                prob=p[model+k][use].values
                L=loss(hits,prob)
                outputs.append(dict(k=k,strat=strat,group=label,model=model,n=len(hits),hits=hits.sum(),
                       expected=prob.sum(),bias=prob.mean()-hits.mean(),loss=L.mean(),
                       hit_loss=L[hits==1].sum(),no_hit_loss=L[hits==0].sum()))
    save(EV/'calibration.csv',pd.DataFrame(outputs))
if __name__=='__main__':run()
