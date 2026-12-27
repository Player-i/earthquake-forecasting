import numpy as np
import pandas as pd
import pytest
from oaf.score import objective, scores, validate
from oaf.uncertainty import components, ci


def test_three_classes_and_nested_binary():
    y = np.array([[0,0],[1,0],[1,1]])
    p = np.tile([.75,.25],(3,1))
    log,br = scores(p,y)
    np.testing.assert_allclose(np.exp(log),[[.25,.25,.75],[.5,.75,.75],[.25,.75,.25]])
    np.testing.assert_allclose(br[:,2],[.0625,.0625,.5625])
    np.testing.assert_allclose(br[:,0],[.875,.375,.875])
    out = objective(log,np.array([False,True,True]))
    np.testing.assert_allclose(out,[log[:,0].mean(),log[1:,0].mean(),log[:,2].mean(),log[1:,2].mean()])


@pytest.mark.parametrize("p",[[.3,.4],[-.1,-.2],[1.1,0.],[np.nan,0.]])
def test_bad_pair(p):
    with pytest.raises(ValueError):
        validate(np.array([p]),1)


def test_components_chain_and_boundary():
    x = pd.DataFrame(dict(t0=[0,2,4,7],t1=[3,5,7,10],reg_lat=[0]*4,
                       reg_lon=[179.9,-179.99,-179.89,-179.89],radius=[10]*4))
    np.testing.assert_array_equal(components(x),[0,0,0,3])
    np.testing.assert_allclose(ci(np.log([1.,4.]),[1,1]),[2.,2.])
