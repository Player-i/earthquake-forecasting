"""Reconstruct the optimization objective and verify every weekly search endpoint."""
import numpy as np
from .search import verify_model,arrays,epoch,DAY,objective,load,DEV,check
from .optimize import certificate

def run():
    solution=verify_model()
    path=load(DEV/'path.csv')
    names=list(path.added)
    f,y,keep,r,banks=arrays(names[1:])
    use=f.t1.le(epoch(2016)-28*DAY).values
    obj=objective([b[use] for b in banks],y[use],keep[use],r[use])
    for j,row in path.iterrows():
        w=np.array([float(row[k] or 0.) for k in names])
        val,g=obj(w)
        check(w.min()>=0 and np.isclose(w.sum(),1,atol=1.e-13,rtol=0),'Infeasible')
        check(abs(val-row.objective)<1e-12,'Objective')
        gap=certificate(w[:j+1],g[:j+1])
        check(gap<=1.001e-8 and abs(gap-row.upper_bound)<1e-12,'Stopping bound')
    check(all(abs(w[i]-solution['simplex'][name])<1e-12 for i,name in enumerate(names)),'Endpoint')
    # Numerical derivatives at an interior point of the final simplex.
    u=np.full(len(w),1/len(w))
    _,deriv=obj(u)
    for d in (np.eye(len(w))[1:]-np.eye(len(w))[0]):
        fin=(obj(u+1e-5*d)[0]-obj(u-1e-5*d)[0])/2e-5
        check(abs(deriv@d-fin)<1e-7,'Finite difference')
    print('Verified',len(path),'endpoints and numerical derivatives. Final gap',gap)
if __name__=='__main__':run()
