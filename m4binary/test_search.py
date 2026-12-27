"""Checks on scoring, forward coverage, split isolation and the binary recipe."""
import numpy as np
import pandas as pd
import pytest
from m4 import freeze,model
from oaf import score
from . import search,lock


def test_excluded_label_cannot_influence_step_selection():
    x,e,y,u,p=search.history()
    train=np.arange(len(x))%3!=0
    n=lock.verify()["rounds"]
    result=search.run((x,e,y,u,p),n,train)[1]
    other_y=np.where(train,y,1-y)
    other_u=np.where(train,u,.999)
    np.testing.assert_array_equal(result,search.run((x,e,other_y,other_u,p),n,train)[1])


def test_original_lock_and_structure():
    w=lock.verify()["weights"]
    x=freeze.frame("history")
    start=score.pair(freeze.read("history_predictions"),"selected")
    end=search.predict(x,start,w)
    outside=x.n3.eq(0).to_numpy()
    np.testing.assert_array_equal(end[outside],start[outside])
    np.testing.assert_allclose(model.separate(end)[0],model.separate(start)[0],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(search.predict(x.iloc[::-1],start[::-1],w)[::-1],end)
    assert set(search.FIELDS).isdisjoint(["usgs4","y4","id","t0","lat","lon","index_time"])
    assert not set(freeze.read("autumn_issues").id).intersection(x.id)
    assert not set(freeze.read("late_issues").id).intersection(x.id)


def test_first_crossing():
    n=lock.verify()["rounds"]
    data=search.history()
    ledger,_=search.run(data,n)
    assert (ledger.gain.iloc[:-1]<1.3).all() and ledger.gain.iloc[-1]>=1.30
    assert ledger.agent.nunique()==n
    with pytest.raises(ValueError,match="crossing"):
        search.run(data,n+1)


def test_forward_counts_and_arithmetic():
    d=pd.read_csv(search.OUT/"forward_cases.csv",float_precision="round_trip")
    mature=d.t1.to_numpy()+28*model.DAY
    assert np.array_equal(d.prior_count,[sum(mature<=t) for t in d.cat_end])
    assert d.prior_count.iloc[0]==0
    assert d.forward4.iat[0]==d.original4.iat[0]
    p=d.forward4.to_numpy()
    ref=d.usgs4.to_numpy()
    y=d.y4.to_numpy()
    def assigned(q):
        return np.clip(np.where(y,q,1-q),1e-6,1-1e-6)
    ratio=np.exp(np.log(assigned(p)/assigned(ref)).mean())
    tab=pd.read_csv(search.OUT/"forward.csv")
    assert ratio==pytest.approx(tab.query("subset=='all_active' and model=='forward'").gain.iat[0],abs=1e-12)
