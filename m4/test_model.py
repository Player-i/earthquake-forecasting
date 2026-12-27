import numpy as np
import pandas as pd
from scipy.optimize import minimize
from . import model,search


def test_path_uses_only_mature_active_labels():
    x,y,u=search.training()
    a=x[x.n3>0].iloc[:6].copy().reset_index(drop=True)
    a['t1']=np.arange(1,7)*model.DAY
    a.loc[1,'n3']=0
    a['cat_end']=[1,2,3,4,28,29]
    a.cat_end*=model.DAY
    a['climbed3']=.5
    a['climbed4']=.1
    forecast=[]
    for labels in (np.zeros(6),np.array([0,1,1,1,1,1]),np.ones(6)):
        path=model.prior_path(a,labels)
        assert path.training_n.max()==5
        forecast.append(model.correct(a,path))
    np.testing.assert_array_equal(forecast[0],forecast[1])
    np.testing.assert_array_equal(forecast[0][:5],forecast[2][:5])
    assert forecast[0][5,1]<forecast[2][5,1]
    np.testing.assert_array_equal(forecast[0][1],[.5,.1])


def test_recalibration_matches_direct_optimizer():
    x,y,_=search.training()
    y=y[x.n3>0,1]
    x=x[x.n3>0]
    beta=model.fit(x,y)
    def objective(b):
        eta=model.log_odds(x.climbed4.to_numpy())+model.design(x)@b
        return (np.logaddexp(0,eta)-eta*y).sum()+.5*(((b-model.PRIOR)/model.SD)**2).sum()
    opt=minimize(objective,np.zeros(4))
    np.testing.assert_allclose(opt.x,beta,rtol=0,atol=5e-6)
    raw=x[["climbed3","climbed4"]].to_numpy()
    calibrated=model.correct(x,model.prior_path(x,y))
    np.testing.assert_allclose(model.separate(raw)[0],model.separate(calibrated)[0],atol=1e-12)


def test_conditional_parameterization():
    p=np.array([[0,0],[1,1],[.5,.5],[.5,.25],[1,0],[1,.7]])
    np.testing.assert_allclose(model.combine(*model.separate(p)),p)


def test_guards():
    assert search.admissible(np.full(6,.001))
    for i in range(6):
        d=np.full(6,.05)
        d[i]=-.011
        assert not search.admissible(d)


def test_no_external_training_and_no_inactive_changes():
    x,y,u=search.training()
    path=model.prior_path(x,y[:,1])
    assert path.training_n.max()==47
    assert path.training_hits.max()==8
    log=pd.read_csv(search.OUT/"rounds.csv")
    p=search.predict(x,path,log.weight)
    q=search.predict(x.iloc[::-1],path,log.weight)
    np.testing.assert_allclose(p,q[::-1],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(p[x.n3==0],x.loc[x.n3==0,["climbed3","climbed4"]])
