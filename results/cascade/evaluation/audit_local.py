from cascade.data import *
from cascade.predict import forecast
from cascade import replay
from cascade.transfer import sites
from globalbench.catalog import xyz
from pulse.data import verify_separation
issues=[]
with sites():
    for tag in ['replication','transfer']:
        r=EVAL/tag
        verify(r/'predictions.json')
        verify(r/'labels.json')
        cats=catalogs(tag)
        f=load(r/'issues.csv')
        issues.append(f)
        p=load(r/'probs.csv')
        pred=p.copy()
        pred['y']=0
        for n,ids in f.groupby('region').groups.items():
            c=cats[n]
            pt=xyz(c.lat,c.lon)
            t=c.t.to_numpy()
            for i in ids:
                seed=f.iloc[i]
                a,b=np.searchsorted(t,[seed.t0,seed.t1])
                dist=2*R*np.arcsin(np.linalg.norm(pt[a:b]-xyz([seed.lat],[seed.lon]),axis=1)/2)
                pred.loc[i,'y']=int(((c.mag.values[a:b]>=4.95)&(dist<=seed.radius)).any())
        actual=load(r/'anonymous.csv').drop(columns=['case'])
        key=list(actual)
        pd.testing.assert_frame_equal(actual.sort_values(key).reset_index(drop=True),pred[key].sort_values(key).reset_index(drop=True),check_exact=True)
        print(tag,'checked independent label matching',len(f),int(actual.y.sum()),flush=True)
        if tag=='transfer':
            main=f[['id','ms_time','mag','depth','lat','lon','region']]
            c=pd.concat([v.assign(region=n) for n,v in cats.items()],ignore_index=True)[['region','t','lat','lon','depth','mag']]
            out=forecast(main,c)
            assert p.id.equals(out.id)
            delta=np.abs(out[['base5','chain5','candidate5']].values-p[['base','chain','candidate']].values)
            print('CLI max errors',delta.max(axis=0),flush=True)
            assert np.all(delta<1e-10)
verify_separation(pd.concat(issues).sort_values('ms_time',ignore_index=True))
print('Checked separation across both stages')

# Exploratory proximity diagnostic. This is not a declustering model.
# Join seeds within 100 km and 30 days including transitive links.
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
for tag,f in zip(['replication','transfer'],issues):
    t=f.ms_time.values
    cand=cKDTree(xyz(f.lat,f.lon)).query_pairs(2*np.sin(100/(2*R)),output_type='ndarray')
    a,b=cand.T
    use=np.abs(t[a]-t[b])<=30*DAY
    g=coo_matrix((np.ones(use.sum()),(a[use],b[use])),shape=(len(f),len(f)))
    _,group=connected_components(g,directed=False)
    perm=np.random.default_rng(75311).permutation(len(f))
    assert np.all(f.region.values[perm]==load(EVAL/tag/'anonymous.csv').region.values)
    save(EVAL/tag/'proximity.csv',pd.DataFrame(dict(case=np.arange(len(f))+1,group=group[perm]+1)))
# Direct comparison with the original Pulse code, recalculating solely its
# pre-2017 calibrations and evaluating the two locked methods on the same rows.
from pulse.transport import estimate
r=EVAL/'replication'
f=load(r/'issues.csv')
h=load(r/'history.csv')
ref=load(r/'probs.csv')
old=estimate(f,h,catalogs('replication'))
for name,key in [('base','matched'),('chain','lead')]:
    delta=np.max(np.abs(old[key][:,1]-ref[name].values))
    print('Original Pulse parity',name,delta,flush=True)
    assert delta<1.e-10
