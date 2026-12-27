"""Evidence that current, future, and unavailable labels cannot enter selection."""
import json
import numpy as np
import pandas as pd
import pytest
from chron import engine as eng
from oaf import score


def test_future_changes_are_invisible():
    x=eng.baseline()
    z=eng.propose(x)
    y=score.outcomes(x)[:,1]
    old=eng.rolling(x,z,y)
    for j in (0,12,24,25,37,46):
        # Flip all outcomes not mature at the current decision's cutoff.
        hidden=x.t1.to_numpy()+28*eng.DAY>x.cat_end.iat[j]
        m,w,_=eng.at(x,z,np.where(hidden,1-y,y),x.cat_end.iat[j])
        assert hidden[j] and not (hidden&m).any()
        np.testing.assert_allclose(w@z[j],old[0][j],atol=1e-14,rtol=0)
        assert old[3].prior_n.iat[j]==m.sum()


def test_guard_rejects_one_case_improvement_and_single_class():
    start=np.full(10,.5)
    trial=start.copy()
    trial[0]=.05
    z=np.column_stack((start,trial))
    for y in [np.arange(10)%2,np.zeros(10)]:
        w,t=eng.choose(z,y)
        np.testing.assert_array_equal(w[-1],[1,0])
        assert t[0,1]==0
    # Genuine gains on multiple training examples can be accepted.
    y=np.arange(10)%2
    z[:,1]=np.where(y==1,.8,.2)
    w,t=eng.choose(z,y)
    assert t[0,1]==1 and w[-1,0]==pytest.approx(2/12)


def test_time_boundary_and_empty_history():
    x=pd.DataFrame({"t1":np.array([1,2])*eng.DAY})
    z=np.array([[.5,.9],[.7,.3]])
    y=np.array([1,0])
    mask,steps,t=eng.at(x,z,y,29*eng.DAY)
    assert list(mask)==[True,False] and steps[-1,0]==1
    np.testing.assert_array_equal(eng.at(x,z,y,0)[1][-1],[1,0])


def test_all_rounds_lock_and_locality():
    eng.verify()
    x=eng.baseline()
    p=eng.propose(x)
    np.testing.assert_allclose(eng.propose(x.iloc[::-1])[::-1],p,rtol=0,atol=1e-13)
    assert not set(["y4","usgs4","id","cat_end","t1","lat","lon","split"])&set(eng.COLUMNS)
    f=pd.read_csv(eng.OUT/"proposals.csv")
    assert f.agent.nunique()==30 and len(f)==30 and p.shape==(47,31)
    doc=json.loads((eng.OUT/"weights.json").read_text())
    assert doc["plan_sha256"]==eng.digest(eng.OUT/"plan.json")
    assert np.all(np.array(doc["weights"])>=0)
    assert sum(doc["weights"])==pytest.approx(1)
    assert doc["earliest_cutoff_ms"]==int(x.t1.max()+28*eng.DAY)


def test_external_absent_and_bounds():
    d=pd.read_csv(eng.OUT/"cases.csv")
    ids=set(d.id)
    for name in ["late","autumn"]:
        assert not ids.intersection(eng.freeze.read(name+"_issues").id)
    p=pd.read_csv(eng.OUT/"issue_only.csv").drop(columns="id").to_numpy()
    assert (d["rolling"]>=p.min(axis=1)-1e-12).all() and (d["rolling"]<=p.max(axis=1)+1e-12).all()
    rows=pd.read_csv(eng.OUT/"scores.csv")
    for _,f in rows.groupby("panel"):
        upper=f[f.model=="oracle_bound"].gain.iat[0]
        assert upper<f.ceiling.iloc[0]<1.5
        assert f[f.model=="rolling"].gain.iat[0]<=upper


def test_issue_order_does_not_control_history():
    x=eng.baseline()
    y=score.outcomes(x)[:,1]
    z=eng.propose(x)
    rng=np.random.default_rng(4)
    order=rng.permutation(len(y))
    a=eng.rolling(x,z,y)[0]
    b=eng.rolling(x.iloc[order].reset_index(drop=True),z[order],y[order])[0]
    np.testing.assert_allclose(a[order],b,atol=1e-12,rtol=0)
