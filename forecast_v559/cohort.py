"""Outcome-blind modern 30-day monthly release screen.
Usage: python -m forecast_v559.cohort DATA AUTUMN_RAW OUTPUT
No forecast probabilities, verification counts or target catalogs used.
"""
import sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from forecast_v551.cohort import PINS,WEEKS,META,GEO,checked,DAY,FIELDS,angle,EVENT
from forecast_v526.analyze import ROOT
from forecast_v555.cohort import geom
from forecast_v531.cohort import aliases

START=pd.Timestamp('2026-10-03').value//10**6
END=pd.Timestamp('2026-11-20').value//10**6
PINS_NEW={
  24:"0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269",
  42:"1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8",
  43:"53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327",
  55:"d6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054",
}
SCREEN_PINS={
51:"3c5928001b94f30662db59ff6d20509aba6ef7746f609637c738c1f9c8967664",
53:"d3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15",
54:"9419440623e2918728eace9b179a74b621414e08381a3beb04100de78b5c48f5",
56:"b47a4f972ade9f6b17d69b635a7c11c8064fca9a925f7000793453a64141b707",
57:"48078f9a45c0b354a516d7b58532ca758b0a194e7baa070878a45192de7c378c",
}
def read(path,pin,cols):
    if sha256(path.read_bytes()).hexdigest()!=pin: raise ValueError(f"changed: {path}")
    return pd.read_csv(path,usecols=lambda c:c in cols,float_precision='round_trip')

def screen(data,raw):
    past=set()
    for v,pin in PINS.items():
        d=read(ROOT/f'v5.{v}/manifest.csv',pin,['event','t0','t1'])
        end=d.t0+7*DAY if v in WEEKS else d.t1
        if end.max()>START: raise ValueError(f'past panel extends beyond start: {v}')
        past.update(d.event)
    for v,pin in SCREEN_PINS.items():
        d=read(ROOT/f'v5.{v}/screen.csv',pin,['event','t1'])
        if d.t1.max()>START: raise ValueError(f'past reserved panel extends beyond start: {v}')
        past.update(d.event)
    # V5.50 ends long before interval. V5.35 is subset of V5.23.
    prior50=read(ROOT/'v5.50/screen.csv',"8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a",['event','t1'])
    if prior50.t1.max()>START: raise ValueError('V5.50 temporal conflict')
    past.update(prior50.event)
    prior=[]; seen=set()
    for v in (24,42,55):
        d=read(ROOT/f'v5.{v}/manifest.csv',PINS_NEW[v],['event','t0','t1','vid','update_time','data_sha256']+GEO)
        past.update(d.event)
        for r in d.dropna(subset=['t0']).itertuples():
            t=int(r.t0); end=int(r.t1) if v==55 else t+7*DAY
            if end<=START or (r.vid,t) in seen: continue
            seen.add((r.vid,t))
            if v==55: lat,lon,rad=(getattr(r,c) for c in GEO)
            else:
                p=raw/str(int(r.update_time))/'forecast_data.json'
                if not p.exists() or sha256(p.read_bytes()).hexdigest()!=r.data_sha256:
                    lat,lon,rad=None,None,None
                else: lat,lon,rad,*_=geom(json.loads(p.read_bytes()))
            prior.append((t,end,lat,lon,rad))
    nprior=len(prior)
    p58=read(ROOT/'v5.58/screen.csv',
        "0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f",
        ['event','t0','t1','vid','update_time','all_ids','ms_ids','ms_id']+GEO)
    v58_aliases=set()
    for r in p58.itertuples():
        v58_aliases.update(aliases(r))
        prior.append((r.t0,r.t1,r.reg_lat,r.reg_lon,r.reg_radius))
    past.update(p58.event)
    n58=len(prior)
    seal=read(ROOT/'v5.43/manifest.csv',PINS_NEW[43],
        ['event','t0','update_time','data_sha256'])
    # Only verified issue-time geometry. If unavailable, reserve entire interval spatially.
    maxend=END-1
    seal_count=0
    for r in seal.itertuples():
        t=int(r.t0); end=t+7*DAY
        if t>=END or end<=START: continue
        p=raw/str(int(r.update_time))/'forecast_data.json'
        if not p.exists() or sha256(p.read_bytes()).hexdigest()!=r.data_sha256:
            lat,lon,rad=None,None,None
        else:
            lat,lon,rad,*_=geom(json.loads(p.read_bytes()))
            seal_count+=1
        prior.append((t,end,lat,lon,rad))
    nseal=len(prior)
    print("verified geometry for sealed overlapping windows:",seal_count)
    v=pd.read_csv(checked(data,'versions_qc.csv.gz'),usecols=META,low_memory=False,float_precision='round_trip')
    # Only read cell definitions, never archived probabilities/labels/completeness.
    w=pd.read_csv(checked(data,'scored.csv.gz'),usecols=['vid','kind','above_main','mag','label','t0','t1'])
    w=w[(w.kind=='issued')&(w.label=='1 Month')&~w.above_main&w.mag.isin([3,4])]
    k=['vid','t0','t1']
    d=v.merge(w[w.mag==3][k].merge(w[w.mag==4][k],on=k,validate='one_to_one'),on='vid',validate='one_to_one')
    eta=set(v.loc[v.model_name.str.startswith('Epidemic',na=False),'event'])
    a=(d.creation_time-d.ms_time)/DAY
    sel=(d.source.eq('us')&d.has_fd&~d.region_filled&d.model_name.str.startswith('Reasenberg-Jones',na=False)
         &d.region_class.eq("['SphRegionCircle']")&~d.event.isin(eta|{EVENT})
         &(d.cat_end-d.ms_time>=60*DAY)&(d.cat_end<=d.creation_time)&(d.creation_time<=d.update_time)
         &(d.update_time<=d.t0-300000)&(d.t1-d.t0==30*DAY)&(a%1==0)&(d.t0>=START)&(d.t1<=maxend)
         &(d.ms_time>=pd.Timestamp('2026-01-01').value//10**6)
         &(111.12*angle(34.5,-118,d.reg_lat,d.reg_lon)>600+d.reg_radius))
    d=d[sel].copy();d['age']=a[sel].astype(int)
    if not np.isfinite(d[GEO].to_numpy()).all(): raise ValueError('bad circle')
    # Aliases from pinned mainshock identifiers, including prior panel events.
    past_aliases=set(past)
    sealed_aliases=set(seal.event)
    for r in v[v.event.isin(past)].itertuples(): past_aliases.update(aliases(r))
    for r in v[v.event.isin(sealed_aliases)].itertuples(): sealed_aliases.update(aliases(r))
    # Alias check all sealed mainshocks even not in archive: official detail metadata.
    for e in seal.event:
        p=raw.parent/'meta'/f'{e}.json'
        if not p.exists(): raise ValueError(f'missing V5.43 alias metadata: {e}')
        j=json.loads(p.read_bytes())
        sealed_aliases.update(j['properties']['ids'].strip(',').split(','))
        sealed_aliases.add(j['id'])
    used=set(v58_aliases); picks=[]; reasons={"v558_or_selected_alias":0,"sealed_alias":0,"earlier_overlap":0,"v558_overlap":0,"sealed_overlap":0,"selected_overlap":0,"selected":0}; remaining=set()
    print('metadata matched before overlap:',len(d),d.event.nunique(),'maxend',pd.to_datetime(maxend,unit='ms'))
    for r in d.sort_values(['t0','update_time','vid']).itertuples():
        ids=aliases(r)
        if ids&used:
            reasons["v558_or_selected_alias"]+=1
            continue
        if ids&sealed_aliases:
            reasons["sealed_alias"]+=1
            continue
        remaining.add(r.event)
        def overlaps(windows):
            return any(r.t0<u and s<r.t1 and (lat is None or 111.12*angle(r.reg_lat,r.reg_lon,lat,lon)<=r.reg_radius+rad)
                       for s,u,lat,lon,rad in windows)
        if overlaps(prior[:nprior]):
            reasons["earlier_overlap"]+=1
            continue
        if overlaps(prior[nprior:n58]):
            reasons["v558_overlap"]+=1
            continue
        if overlaps(prior[n58:nseal]):
            reasons["sealed_overlap"]+=1
            continue
        if overlaps(prior[nseal:]):
            reasons["selected_overlap"]+=1
            continue
        reasons["selected"]+=1
        picks.append(r.Index); used.update(ids)
        prior.append((r.t0,r.t1,r.reg_lat,r.reg_lon,r.reg_radius))
    print("exclusions:",reasons,"remaining alias events before overlap:",len(remaining))
    out=d.loc[picks,FIELDS+['t1','age']+GEO+['all_ids','ms_ids','ms_id']].copy()
    out['new_mainshock']=[not bool(aliases(r)&past_aliases) for r in d.loc[picks].itertuples()]
    return out
if __name__=='__main__':
    d=screen(Path(sys.argv[1]),Path(sys.argv[2]))
    d.to_csv(sys.argv[3],index=False,mode='x')
    print("selected",len(d),"entirely new sequences",int(d.new_mainshock.sum()))
