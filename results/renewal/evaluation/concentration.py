"""Exploratory deletion checks after scoring. No model fitting."""
from renewal.data import load,EV,save,eligibility,loss,pd,np

def join(arm):
    f=load(EV/(arm+'.csv'))
    for s in ('forecasts','outcomes'):
        f=f.merge(load(EV/f'{arm}_{s}.csv'),on='id',validate='one_to_one')
    return f

def contrast(f,k,ref):
    y=f['y'+str(k)].values
    a=loss(y,f['model'+str(k)].values)
    b=loss(y,f[ref+str(k)].values)
    return 100*(1-a.sum()/b.sum())
def run():
    f=join('early')
    a=f[f.segment.ne('prior') & eligibility(f)[:,1]].copy()
    b=a[~eligibility(a)[:,0]].copy()
    deletion=[]
    for name,s in [('all5',a),('four_to_five',b)]:
        coords=np.floor(s[['lat','lon']].values/10)*10
        for xy in np.unique(coords,axis=0):
            omitted=(coords==xy).all(axis=1)
            deletion.append(dict(task=name,south=xy[0],west=xy[1],n=omitted.sum(),hits=s.loc[omitted,'y5'].sum(),
                vs_spatial=contrast(s[~omitted],5,'spatial'),vs_calibrated=contrast(s[~omitted],5,'calibrated')))
    d=pd.DataFrame(deletion)
    print(d.groupby('task').vs_spatial.agg(['size','min','max']))
    save(EV/'location_checks.csv',d)
    l=join('late')
    data=[]
    for event,group in l.groupby('event'):
        remain=l[l.event!=event]
        data.append(dict(event=event,n=len(group),hits4=group.y4.sum(),hits5=group.y5.sum(),
            vs_usgs4=contrast(remain,4,'usgs'),vs_usgs5=contrast(remain,5,'usgs')))
    df=pd.DataFrame(data)
    print(df[['n','hits4','hits5','vs_usgs4','vs_usgs5']].agg(['min','max','sum']))
    save(EV/'mainshock_checks.csv',df)
    # Post hoc region checks prompted by adjacent high-contribution cells.
    regions=[]
    for task,f,k,ref,S,W in [('cross',a,5,'spatial',40,150),('four_to_five',b,5,'spatial',40,150),
                           ('issued_any',l,4,'usgs',50,-180)]:
        in_box=(f.lat>=S)&(f.lat<60)&(f.lon>=W)&(f.lon<W+20)
        y=f['y'+str(k)].values
        diff=loss(y,f[ref+str(k)].values)-loss(y,f['model'+str(k)].values)
        regions.append(dict(task=task,k=k,reference=ref,south=S,north=60,west=W,east=W+20,
             inside=int(in_box.sum()),hits_inside=y[in_box].sum(),share_net_gain=diff[in_box].sum()/diff.sum(),
             n_remaining=int((~in_box).sum()),hits_remaining=y[~in_box].sum(),
             remaining_gain_pct=contrast(f[~in_box],k,ref)))
    print(pd.DataFrame(regions))
    save(EV/'region_checks.csv',pd.DataFrame(regions))
if __name__=='__main__': run()
