from .data import DAY,dynamic
from .search import concordance
from .rank import pair_matrix,quadratic
import numpy as np
import pandas as pd
def test_dynamic_never_reads_future():
    c=pd.DataFrame(dict(t=[-731*DAY,-730*DAY,-1,0,1,2*DAY,2*DAY+1],
                        depth=[5.,25.,20.,12.,20.,70.,45.],mag=[8.,4.,3.,3.,3.3,3.1,9.],
                        lat=0.,lon=[0.,0.,.15,0.,.01,-.01,0.]))
    f=pd.DataFrame([dict(ms_time=0,lat=0.,lon=0.,mag=3.,depth=12.,radius=10.,n3=2)])
    z=dynamic(c,f)
    pd.testing.assert_frame_equal(z,dynamic(c.iloc[:-1],f))
    assert z.ups[0]==1 and z.downs[0]==1 and z.oldMaxAge[0]==730
    assert z.minGap[0]==1/DAY and z.rankMag[0]==.5
    assert z.relDepth[0]==33 and 0<z.axisRatio[0]<=1
def test_concordance_block_weights():
    p=np.array([[.1,.02],[.1,.025],[.3,.03],[.4,.01],[.5,.02]])
    net=np.array([0,0,0,1,1])
    block=np.array([0,1,1,2,3])
    y=np.array([0,1,0,1,0],bool)
    mat,num=pair_matrix(y,net,block,p)
    assert mat.sum()==3
    assert np.allclose(num.sum(axis=(1,2)),[.5,1])
    w=np.array([[2.,1.,2.,1.]])
    assert quadratic(w,mat)[0]==5
    y2=np.column_stack((y,y))
    assert np.allclose(concordance(p,y2,np.ones_like(y2),net),[1/6,1/3])
    assert np.allclose(quadratic(w,num[0])/quadratic(w,mat),.2)
