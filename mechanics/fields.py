"""Eligibility-aware physical covariates. Distances in km. ENU right handed."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from globalbench.catalog import R,xyz,check,epoch,DAY,sha
from pathlib import Path

HERE=Path(__file__).resolve().parent
COV='fm_dist fm_ok fm_thrust fm_normal fm_strike fm_coherence gps_distance gps_ok gps_shear gps_dilation gps_misfit grid_ok grid_shear grid_dilation stress_count stress_signed stress_abs stress_positive'.split()
INPUT='p mag depth radius n3 n4'.split()+COV
FILES=['fault/gcmt_legacy.csv','gps/ITRF2000_GPS_ENU.csv','gps/GSRM_average_strain_v2.1.txt',
       'stress/static_index.csv','gps/daily/pbo_daily.csv']

def basis(lat,lon):
    a,b=np.radians(lat),np.radians(lon)
    east=np.column_stack([-np.sin(b),np.cos(b),np.zeros_like(a)])
    up=xyz(lat,lon)
    return np.stack([east,np.cross(up,east),up],axis=1)

def planes(a,d,r):
    a,d,r=np.radians(a),np.radians(d),np.radians(r)
    n=np.column_stack([np.cos(a)*np.sin(d),-np.sin(a)*np.sin(d),np.cos(d)])
    along=np.column_stack([np.sin(a),np.cos(a),np.zeros_like(a)])
    s=np.cos(r)[:,None]*along+np.sin(r)[:,None]*np.cross(n,along)
    return n,s

def outer(a,b):
    return a[...,None]*b[...,None,:]

def kelvin(offset,moment,nu=.25):
    """Full-space, traceless moment tensors in Nm, source-to-receiver m, tension positive Pa."""
    r=np.linalg.norm(offset,axis=1)
    v=offset/r[:,None]
    w=(moment@v[...,None])[...,0]
    q=(v*w).sum(1)[:,None,None]
    grad=2*(1-2*nu)*(moment-3*outer(w,v))+3*(q*np.eye(3)+2*outer(v,w)-5*q*outer(v,v))
    return (grad+grad.swapaxes(1,2)+2*nu/(1-2*nu)*np.trace(grad,axis1=1,axis2=2)[:,None,None]*np.eye(3))/(16*np.pi*(1-nu)*r[:,None,None]**3)

class Mechanisms:
    def __init__(self,path):
        f=pd.read_csv(path)
        f=f[f.time.str[:4].astype(int)<2002]
        check(len(f)==18734,'CMT subset')
        self.xyz=xyz(f.centroid_lat,f.centroid_lon)*(R-f.centroid_depth_km.to_numpy()[:,None])
        self.tree=cKDTree(self.xyz)
        self.m0=10.**(1.5*f.mw.to_numpy()+9.1)
        self.guard=np.maximum(5000.,2*(7*self.m0/(16*3e6))**(1/3))
        rot=basis(f.centroid_lat,f.centroid_lon).swapaxes(1,2)
        self.receiver=[]
        self.style=0.
        for k in ['1','2']:
            a,d,r=(f[n+k].to_numpy() for n in ['strike','dip','rake'])
            n,s=planes(a,d,r)
            self.receiver.append(((rot@n[...,None])[...,0],(rot@s[...,None])[...,0]))
            thrust=(r>=45)&(r<=135)
            normal=(r<=-45)&(r>=-135)
            self.style+=.5*np.column_stack([thrust,normal,~(thrust|normal)])
        n,s=self.receiver[0]
        self.dc=outer(n,s)+outer(s,n)
    def compute(self,target):
        nearest,idx=self.tree.query(target)
        ans=np.zeros((len(target),10))
        ans[:,0]=nearest
        for i,members in enumerate(self.tree.query_ball_point(target,300.)):
            if not len(members): continue
            j=np.array(members)
            delta=target[i]-self.xyz[j]
            dist=np.linalg.norm(delta,axis=1)
            k=np.argsort(dist)[:12]
            w=1/(1+(dist[k]/60.)**2)
            w/=w.sum()
            ans[i,1]=1
            ans[i,2:5]=w@self.style[j[k]]
            ans[i,5]=np.linalg.norm(np.einsum('i,ijk->jk',w,self.dc[j[k]]))/np.sqrt(2)
            keep=(dist*1000>=self.guard[j])&(j!=idx[i])
            if not keep.any(): continue
            src=j[keep]
            stress=kelvin(delta[keep]*1000,self.dc[src]*self.m0[src,None,None])/1000.
            cfs=0.
            for norm,slip in self.receiver:
                n,s=norm[idx[i]],slip[idx[i]]
                cfs+=.5*((stress@n)@(s+.4*n))
            total=np.abs(cfs).sum()
            ans[i,6:]=[len(src),cfs.sum(),total,np.maximum(cfs,0).sum()/total if total else 0]
        return pd.DataFrame(ans,columns=COV[:6]+COV[-4:])

def gps(g,b):
    g=g[(g.sigma_e<=5)&(g.sigma_n<=5)]
    local=basis(g.lat,g.lon)
    g_en=g[["east","north"]].values
    velocity=np.einsum('ij,ijk->ik',g[['east','north']].values,local[:,:2,:])
    sigma2=1+g.sigma_e.to_numpy()**2+g.sigma_n.to_numpy()**2
    dist,j=cKDTree(local[:,2]).query(b[:,2],k=12)
    dist=2*R*np.arcsin(dist/2)
    out=np.zeros((len(b),5))
    out[:,0]=dist[:,0]
    for i,d in enumerate(dist):
        k=j[i,d<=2000]
        if len(k)<4: continue
        w=1/((1+(d[d<=2000]/700)**2)*sigma2[k])
        w/=w.sum()
        x=R*local[k,2]@b[i,:2].T
        # Tangential velocity of a rigid plate: e = omega.north, n = -omega.east.
        axes=np.stack([local[k,1],-local[k,0]],axis=1)
        mat=(np.sqrt(w[:,None,None])*axes).reshape(-1,3)
        obs=(np.sqrt(w[:,None])*g_en[k]).reshape(-1)
        rotation=np.linalg.lstsq(mat,obs,rcond=None)[0]
        y=(velocity[k]-np.cross(rotation,local[k,2]))@b[i,:2].T
        x-=w@x
        y-=w@y
        xx=x.T@(w[:,None]*x)
        if np.linalg.eigvalsh(xx)[0]<50**2: continue
        fit=np.linalg.solve(xx,x.T@(w[:,None]*y))
        exx,eyx,exy,eyy=1000*fit.ravel()
        out[i,1:]=[1,np.hypot(exx-eyy,exy+eyx),exx+eyy,np.sqrt(w@((y-x@fit)**2).sum(axis=1))]
    return pd.DataFrame(out,columns=COV[6:11])

def join(frame,folder):
    f=frame.reset_index(drop=True)
    expected={s.split()[1]:s.split()[0] for s in (HERE/'sources.sha256').read_text().splitlines()}
    for path in FILES: check(sha(folder/path)==expected[path],path)
    check(f.ms_time.min()>=epoch(2004) and f.id.is_unique,'Wrong period or duplicates')
    b=basis(f.lat,f.lon)
    pt=b[:,2]
    me=Mechanisms(folder/FILES[0]).compute(pt*(R-f.depth.to_numpy()[:,None]))
    vel=gps(pd.read_csv(folder/FILES[1]),b)
    grid=np.loadtxt(folder/FILES[2],usecols=range(5))
    d,idx=cKDTree(xyz(*grid[:,:2].T)).query(pt)
    available=(d<=2*np.sin(30/(2*R)))&(f.ms_time.to_numpy()>=epoch(2015))
    xx,yy,xy=grid[idx,2:].T
    vel['grid_ok']=available.astype(int)
    vel['grid_shear']=np.where(available,np.hypot(xx-yy,2*xy),0)
    vel['grid_dilation']=np.where(available,xx+yy,0)
    cov=pd.concat([f[['id']],me,vel],axis=1)[['id']+COV]
    check(np.isfinite(cov[COV]).all().all(),'Nonfinite feature')
    # Coverage records have no path into the model matrix.
    audit=f[['id']].copy()
    for source,a in pd.read_csv(folder/FILES[3]).groupby('dataset'):
        release=pd.to_datetime(a.use_after_utc,utc=True).astype('datetime64[ms, UTC]').astype('int64').values
        eligible=cKDTree(xyz(a.lat,a.lon)).query_ball_point(pt,2*np.sin(f.radius.values/(2*R)))
        positive=a.positive.to_numpy()
        seen=[np.array(k,dtype=int)[release[k]<=t] for k,t in zip(eligible,f.cat_end)]
        audit[source+'_points']=[len(k) for k in seen]
        audit[source+'_positive_fraction']=[positive[k].mean() if len(k) else np.nan for k in seen]
    pbo=pd.read_csv(folder/FILES[4])
    audit['daily_stations']=0
    for name,g in pbo.groupby('station'):
        r=g.iloc[0]
        t=pd.to_datetime(g.date,utc=True).astype('datetime64[ms, UTC]').astype('int64').values
        end=f.cat_end.values
        nearby=np.linalg.norm(pt-xyz([r.lat_ref],[r.lon_ref]),axis=1)<=2*np.sin(100/(2*R))
        released=end>=int(pd.Timestamp(g.release_date.max(),tz='UTC').timestamp()*1000)+DAY
        recent=np.searchsorted(np.sort(t),end-DAY,side='right')>np.searchsorted(np.sort(t),end-30*DAY)
        audit['daily_stations']+=(nearby&released&recent).astype(int)
    return cov,audit
