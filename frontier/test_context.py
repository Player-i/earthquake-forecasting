import numpy as np
import pandas as pd
from .data import extras,DAY,eligibility,check
from .controls import design
from .forward import Q
def test_depth_cutoffs():
    c=pd.DataFrame(dict(t=[-731*DAY,-730*DAY,-1,0,1,2*DAY,2*DAY+1],
                        depth=[5.,25.,20.,12.,20.,70.,45.],mag=[7.,5.,4.,3.,3.,3.,6.],
                        lat=0.,lon=[0.,0.,.15,0.,.01,-.01,0.]))
    f=pd.DataFrame([dict(ms_time=0,lat=0.,lon=0.,depth=12.,radius=10.,n3=2)])
    z=extras(c,f)
    pd.testing.assert_frame_equal(z,extras(c.iloc[:-1],f))
    assert z.core730[0]==1 and z.near730[0]==2 and z.coreLast[0]==730.
    assert z.near1[0]==1 and z.coreMax[0]==5 and z.core5yr[0]==1
    assert z.afSep[0]==58 and z.afDepth[0]==45 and z.afFrac[0]==.5
    assert z.afRad[0]<1e-12 and 1<z.afSpan[0]<1.2
def test_empty_lookback():
    c=pd.DataFrame([dict(t=10,depth=8.,mag=3.,lat=-4.,lon=113.)])
    f=pd.DataFrame([dict(ms_time=0,lat=-4.,lon=113.,depth=15.,radius=10.,n3=1)])
    row=extras(c,f).iloc[0]
    assert row.nearLast==731 and row.nearDepth==15 and row.nearFrac==0 and row.core730==0
    assert row.afSpan==0 and row.nearM3mean==3
def test_network_design():
    x=pd.DataFrame(dict(q4=[.2,.1],net=[8,9]))
    a=design(x,Q,0,False)
    assert a.shape==(2,12) and np.array_equal(a[:,-2:],np.eye(2))
