"""Extract reported GeoNet earthquakes from the Chris Rollins NZ_icat2 snapshot."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
URL = ('https://raw.githubusercontent.com/earjcr1/NZ_icat2/'
       '85ad7402a0efae01930cf9e495cec8a5117cc167/NZcat_EID_MLNZ20s_NZCMTs.csv')
SHA = 'd646180db4673cc2572729b2df99dccee0bd3c127d543dde7377606d6cc7b901'
CHECK_URL = ('https://raw.githubusercontent.com/D1amond-GIT/nz-earthquake-analysis/'
             '84a6b625963e222aa01e95872916847bbb82527d/data/earthquakes-2016-2010.csv')
CHECK_SHA = '4b9e72849b3b7f19020b959d472ef9c479c433224f666ef88855436b53475383'
SCHEMA = pa.schema([('id',pa.large_string()), ('t',pa.int64()),
                    *[(name,pa.float64()) for name in ('lat','lon','depth','mag')]])
COLUMNS = ['id','eventtype','year','month','day','hour','min','sec',
           'lat_GN','lon_GN','depth_GN','mag_GN']


def fetch(name, url, sha):
    path = ROOT / name
    if not path.exists():
        part = path.with_suffix('.part')
        with urlopen(url,timeout=120) as source, part.open('wb') as out:
            shutil.copyfileobj(source, out)
        if hashlib.sha256(part.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Unexpected download for {name}')
        part.replace(path)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Unexpected local bytes for {name}')
    return path


def origin_time(d):
    fields = d[['year','month','day','hour','min','sec']].rename(
        columns={'min':'minute','sec':'second'})
    return pd.to_datetime(fields,utc=True)


def verify_source(d):
    """Compare the training years only against a separate Quake Search export."""
    ref = pd.read_csv(fetch('check.csv',CHECK_URL,CHECK_SHA),dtype={'publicid':'str'})
    ref['ts'] = pd.to_datetime(ref.origintime,utc=True,format='mixed')
    ref = ref.loc[ref.ts.dt.year.between(2010,2016) & (ref.eventtype=='earthquake')]
    matched = ref.merge(d.loc[d.year.between(2010,2016)],
                        left_on='publicid',right_on='id',validate='1:1')
    assert (len(ref),len(matched)) == (18788,18787)
    assert (matched.latitude == matched.lat_GN).all()
    assert ((matched.longitude - matched.lon_GN + 180) % 360 - 180).abs().max() < 1e-9
    assert (matched.depth - matched.depth_GN).abs().max() < 1e-9
    assert (matched.magnitude == matched.mag_GN).all()
    assert (origin_time(matched) - matched.ts).abs().max() < pd.Timedelta('1s')
    print('Cross-check passed on 18,787 common earthquake IDs from 2010–2016.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-training',action='store_true')
    args = parser.parse_args()
    raw = pd.read_csv(fetch('nzcat.csv',URL,SHA),usecols=COLUMNS,dtype={'id':'str'})
    raw = raw.loc[raw.eventtype.eq('earthquake') & raw.year.between(2000,2024)]
    if args.verify_training:
        verify_source(raw.loc[raw.year < 2017])
    # Positive longitudes west of 180 degrees only. No antimeridian wrap.
    keep = (raw.lat_GN.between(-48,-33,inclusive='left')
            & raw.lon_GN.between(165,180,inclusive='left')
            & raw.depth_GN.between(-5,700) & (raw.mag_GN>=2.95))
    data = raw.loc[keep].copy()
    data['id'] = 'geonet:' + data.id
    data['t'] = origin_time(data).dt.as_unit('ms').astype('int64')
    data = data.rename(columns={c+'_GN': c for c in ['lat','lon','depth','mag']})
    if data.id.duplicated().any() or data[SCHEMA.names].isna().any().any():
        raise ValueError('Duplicate source identifiers or incomplete records')
    for name,start,stop in [('train',2000,2017),('test',2017,2025)]:
        frame = data.loc[data.year.between(start,stop-1),SCHEMA.names]
        if set(pd.to_datetime(frame.t,unit='ms',utc=True).dt.year) != set(range(start,stop)):
            raise ValueError(f'Missing calendar year in {name}')
        frame = frame.sort_values(['t','id'],ignore_index=True)
        table = pa.Table.from_pandas(frame,schema=SCHEMA,preserve_index=False)
        pq.write_table(table,ROOT/f'{name}.parquet',compression='zstd')
        print(f'Wrote {name}.parquet for {start}–{stop-1}.')
        if name == 'train':
            print(f'Training rows: {len(frame):,}')


if __name__ == '__main__':
    main()
