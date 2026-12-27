"""Independent reconstruction of the pre-November-2024 exercise. No project imports."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np
from scipy.integrate import quad

import sys, os
dev = Path(sys.argv[1])
root = Path(__file__).resolve().parents[1]
out = root / 'results/training_week'
def read(f):
    return pd.read_csv(out / (f+'.csv'), float_precision='round_trip')
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
plan=json.loads((out/'plan.json').read_text())
recipe=json.loads((out/'recipe.json').read_text())
assert digest(out/'plan.json')==recipe['plan']
for folder, hashes in [(root,plan['hashes']), (out, recipe['hashes']), (Path(os.environ['QUAKE_WORKDIR'])/'stockman/queries', plan['checkpoints'])]:
    for name, h in hashes.items():
        assert digest(folder/name)==h, name
months=pd.date_range('2022-01-01','2024-11-01',freq='MS').strftime('%Y-%m.parquet').tolist()
assert (root/'training_week/catalog.sha256').read_text().splitlines() == [digest(dev/f)+'  '+f for f in months]
frames=[pd.read_parquet(dev/f) for f in months]
for frame,name in zip(frames,months):
    assert frame.time.dt.strftime('%Y-%m.parquet').eq(name).all()
cat=pd.concat(frames).sort_values(['time','id']).reset_index(drop=True)
assert len(cat)==76088 and cat.id.is_unique and cat.type.eq('earthquake').all() and cat.mag.min()>=2.5
assert (cat.time.dt.microsecond%1000).eq(0).all() and cat.depth.between(0,700).all()
t=(cat.time.astype('datetime64[us, UTC]').astype('int64')//1000).to_numpy()
m=cat.mag.to_numpy()
phi,theta=np.radians(cat[['latitude','longitude']].to_numpy()).T
xyz=np.array([np.cos(phi)*np.cos(theta),np.cos(phi)*np.sin(theta),np.sin(phi)]).T
R=np.maximum(10.,10**(.59*m-2.44))
def within(idx,others,overlap=False):
    cord=np.linalg.norm(xyz[others]-xyz[idx],axis=1)
    rad=R[idx]+(R[others] if overlap else 0.)
    return others[cord <= 2*np.sin(np.deg2rad(rad/111.12)*.5)]
def date(ms):
    return pd.Timestamp(ms,unit='ms',tz='UTC')
D,H=86400000,3600000
triggers=np.flatnonzero(m>=4.95)
assert not pd.Series(t[triggers]).duplicated().any()
rows=[]
targets={}
inputs={}
indices=[]
for i in triggers:
    main=cat.time.iat[i]
    end=main+pd.Timedelta(days=2)
    start=end.floor('h')+pd.Timedelta(hours=1)
    finish=start+pd.Timedelta(days=7)
    if str(main.date())<'2022-02-01' or finish>pd.Timestamp('2024-11-01',tz='UTC'):continue
    prev=triggers[(t[triggers]<t[i]) & (t[triggers]>=t[i]-30*D)]
    if len(within(i,prev,True)): continue
    obs=np.arange(i+1,np.searchsorted(t,t[i]+2*D,side='right'))
    obs=within(i,obs[m[obs]>=2.95])
    if not len(obs):continue
    assert np.max(t[obs])<=t[i]+2*D<start.value//1000000
    inputs[i]=set(obs) | {i}
    if finish<=pd.Timestamp('2023-12-04',tz='UTC'): tag='train'+str(start.year)
    elif start.year==2024: tag='validation'
    else: tag='gap'
    a,b=start.value//1000000,finish.value//1000000
    if tag!='gap':
        near=np.arange(*np.searchsorted(t,[a,b]))
        targets[i]=set(within(i,near[m[near]>=3.95]))
    indices.append(i)
    rows.append([cat.id.iat[i],t[i],t[i]+2*D,a,b,2,(a-t[i])/D,m[i],cat.depth.iat[i],cat.latitude.iat[i],cat.longitude.iat[i],cat.latitude.iat[i],cat.longitude.iat[i],R[i],-5,700,3,*[(m[obs]>=k-.05).sum() for k in range(3,8)],tag])
ref=read('issues')
f=pd.DataFrame(rows,columns=ref.columns)
pd.testing.assert_frame_equal(f,ref,check_dtype=False,atol=1e-12,rtol=1e-12)
tr=f.split.str.startswith('train').to_numpy()
va=f.split.eq('validation').to_numpy()
ix=np.array(indices)
for k,i in enumerate(ix):
    overlap=ix[(np.abs(f.t0-f.t0.iat[k])<7*D) & (ix!=i)]
    assert not len(within(i,overlap,True))
all_obs=set().union(*inputs.values())
all_out=set().union(*targets.values())
assert all_obs.isdisjoint(all_out)
assert len(all_out)==sum(map(len,targets.values()))
assert f.t1[tr].max()+28*D<=f.t0[va].min()
print('All regions and issue inputs agree.',f.groupby('split').size().to_dict())
print('Last training end, first validation mainshock, start, end:',*[date(v) for v in [f.t1[tr].max(), f.ms_time[va].min(),f.t0[va].min(),f.t1[va].max()]])
print('Gap in days to validation start, mainshock, 30 day veto start:',(f.t0[va].min()-f.t1[tr].max())/D,(f.ms_time[va].min()-f.t1[tr].max())/D,(f.ms_time[va].min()-30*D-f.t1[tr].max())/D)
for mask,name in [(tr,'train'),(va,'labels')]:
    labels=read(name)
    assert labels.id.tolist()==f.id[mask].tolist()
    np.testing.assert_array_equal(labels.y4,[int(bool(targets[i])) for i in ix[mask]])
    print(name,'n=',len(labels),'hits=',labels.y4.sum(),'actual events=',sum(len(targets[i]) for i in ix[mask]))
init=read('start')
z=read('proposals')
assert z.id.equals(f.id) and init.id.equals(f.id)
close(init.p0,z.p0)
def integral(a,b):
    return quad(lambda x:(x+.02)**-1.1,a,b,epsabs=1.e-13)[0]
omori=np.array([integral(u,u+7) for u in f.start])/integral(0,2)
rate=1+.6/(2*10**(.9*(f.mag-6)))
close(z.r01,1-(rate/(rate+omori))**(.6+f.n4))
def ll(y,p):
    return np.log(np.clip(y*p+(1-y)*(1-p),1e-6,1-1e-6))
y=read('train').y4.to_numpy()
phat=z.p0.to_numpy()
anchor=1.
for j,key in enumerate(z.columns[2:]):
    best=(0.,0.)
    for w in [.125,.25,.5,.75]:
        pred=phat[tr]*(1-w)+z[key].to_numpy()[tr]*w
        if anchor*(1-w)<.125:continue
        stats=[]
        for year in ('train2022','train2023'):
            k=f.split[tr].eq(year).to_numpy()
            if np.mean((pred[k]-y[k])**2)>np.mean((phat[tr][k]-y[k])**2) or len(set(y[k]))!=2:break
            stats.append(np.sort(ll(y[k],pred[k])-ll(y[k],phat[tr][k]))[:-1].mean())
        if len(stats)==2 and min(stats)>=.0005 and min(stats)>best[0]:
            best=(min(stats),w)
    merit,w=best
    phat=phat*(1-w)+w*z[key].to_numpy()
    anchor*=1-w
    gain=np.exp(np.mean(ll(y,phat[tr])-ll(y,init.p0.to_numpy()[tr])))
    close([w,merit,anchor,gain],read('rounds').iloc[j,3:].to_numpy(dtype=float))
    if w:print('Accepted',key,w,'minimum trimmed improvement',merit,'gain',gain)
assert list(recipe['weights'].values())==[.25,.75]+[0.]*11
p=read('predictions')
assert p.id.tolist()==f.id[va].tolist()
close(p.candidate,phat[va])
close(p[['p0','etas']],init[['p0','etas']][va])
close(p[['t0','t1']],f[['t0','t1']][va])
y=read('labels').y4.to_numpy()
draw=np.random.default_rng(523).choice(len(y),size=(20000,len(y)),replace=True)
for name in ['p0','etas','candidate']:
    pred=p[name].to_numpy()
    logp=ll(y,pred)
    delta=logp-ll(y,p.p0.to_numpy())
    ci=np.exp(np.quantile(np.mean(delta[draw],axis=1),[.025,.975]))
    stats=[len(y),y.sum(),pred.sum(),np.exp(delta.mean()),*ci,np.mean((pred-y)**2),(pred<.01).sum(),(pred>.99).sum(),(logp<np.log(.05)).sum(),delta[y==1].sum(),delta[y==0].sum(),np.exp(np.sort(delta)[:-1].mean())]
    close(stats,read('scores').set_index('model').loc[name].to_numpy())
    print(name,stats)
print('PASS')
