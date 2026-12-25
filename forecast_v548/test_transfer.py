import numpy as np
import pandas as pd
from forecast_v547.model import forecast as previous
from forecast_v548.replay import forecast, panel, REFS, decision


def test_exact_ablation():
    args = ([1.,5.,50.,77.],1,80,80.1,3.1,30)
    old,new = previous(*args),forecast(*args)
    np.testing.assert_array_equal(old["always_local"],new["candidate"])
    np.testing.assert_array_equal(old["candidate"],new["mixture"])
    assert "always_local" not in new


def test_lead_and_third_reference():
    d = pd.DataFrame(dict(event=list("aabc"),vid=range(4),lat=0,lon=0,radius=5,
                          t0=np.arange(4)*2,t1=np.arange(4)*2+1,
                          y3=1,y4=1,lead=[1,299.99,300,321]))
    for k in (*REFS,"candidate","half"):
        d[k+"3"] = .9
        d[k+"4"] = {"candidate":.5,"mixture":.6}.get(k,.1)
    t = pd.DataFrame(panel(d,["candidate","nested","mixture"]))
    assert set(t.loc[t.panel=="lead_300s","decisions"])=={2}
    assert set(t.loc[t.panel=="all","sequences"])=={3}
    assert decision(t)[0] and not decision(t,REFS)[0]
