"""Extract JMA natural earthquakes from the pinned final-bulletin mirror."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COMMIT = '965ad8bfc77b2ae583c8f02d7a7b519dbbe8da51'
RAW = f'https://raw.githubusercontent.com/u1oishi-hallows/quake-timeline/{COMMIT}/data/'
MONTHS = [f'{year:04}-{month:02}' for year in range(2000, 2024) for month in range(1, 13)]
DIR = Path(__file__).resolve().parent
CACHE = DIR / 'raw'


def obtain(item):
    name, record = item
    local = CACHE / (name + '.csv')
    for attempt in range(4):
        try:
            if local.exists():
                data = local.read_bytes()
            else:
                with urlopen(RAW + record['file'], timeout=90) as response:
                    data = response.read()
            if len(data) != record['bytes']:
                raise ValueError(f'{name} size mismatch')
            digest = hashlib.sha256(data).hexdigest()
            if 'sha256' in record and record['sha256'] != digest:
                raise ValueError(f'{name} hash mismatch')
            if not local.exists():
                local.write_bytes(data)
            return (name, {**record, 'sha256':digest})
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download():
    CACHE.mkdir(exist_ok=True)
    lock = DIR / 'sources.json'
    if lock.exists():
        expected = json.loads(lock.read_text())
    else:
        with urlopen(RAW + 'manifest.json',timeout=90) as response:
            manifest = json.load(response)
        assert manifest['timezone'] == '+09:00'
        expected = {name:{k:manifest['months'][name][k] for k in ['file','bytes','rows']}
                    for name in MONTHS}
        assert all(manifest['months'][name]['src']=={'C':expected[name]['rows']} for name in MONTHS)
    assert list(expected) == MONTHS
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = dict(pool.map(obtain, expected.items()))
    if not lock.exists():
        lock.write_text(json.dumps(records, indent=2)+'\n')
    print(f"Verified {len(records)} final monthly files at {COMMIT}",flush=True)
    return records


SOURCE = 'Japan Meteorological Agency, Seismological Bulletin of Japan (https://www.data.jma.go.jp/eqev/data/bulletin/hypo.html)'
MIRROR = 'https://github.com/u1oishi-hallows/quake-timeline/tree/' + COMMIT
PROCESSING = ('JMA data decoded by u1oishi-hallows/quake-timeline. The earthquake-forecasting project '
              'selected natural earthquakes with published magnitude 1 >= 2.95, converted JST to UTC, '
              'and generated source-row identifiers. This derivative was prepared independently of JMA.')
UTC_BOUNDS = {'train': ('2000-01-01T00:00:00Z', '2017-01-01T00:00:00Z'),
              'test': ('2017-01-01T00:00:00Z', '2023-12-31T15:00:00Z')}


def read_month(name, record):
    # Empty magnitudes and depths are represented by empty CSV fields.
    data = pd.read_csv(CACHE / (name + '.csv'), dtype={'aux':str, 'q':str, 'src':str},
                       usecols=['t','lat','lon','dep','mag','src','q','aux'])
    assert len(data) == record['rows'] and (data.src == 'C').all()
    assert data.t.str.startswith(name+'-').all()
    keep = (data.aux == '1') & data.q.isin(list('KkSsAa')) & (data.mag >= 2.95)
    frame = data.loc[keep, ['t','lat','lon','dep','mag']].copy().rename(columns={'dep':'depth'})
    # This is the physical 1-based CSV line including the header (first event line = 2).
    frame.insert(0,'id',[f'jma:{name}:{line:06d}' for line in frame.index + 2])
    # Fixed offset for years in scope. Calculate milliseconds with no float timestamps.
    local = pd.to_datetime(frame.t, format='%Y-%m-%dT%H:%M:%S.%f', errors='raise')
    utc = local - pd.Timedelta(hours=9)
    frame['t'] = utc.to_numpy(dtype='datetime64[ms]').astype('int64')
    return frame.astype({'lat':'float64','lon':'float64','depth':'float64','mag':'float64'})


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run():
    files = download()
    pieces = [read_month(name,record) for name,record in files.items()]
    events = pd.concat(pieces,ignore_index=True).sort_values(['t','id'],ignore_index=True)
    assert events.id.is_unique and events.t.mod(100).eq(0).all()
    assert events.notna().all().all() and np.isfinite(events.iloc[:,1:]).all().all()
    assert events.lat.between(-90,90).all() and events.lon.between(-180,180).all()
    assert events.mag.ge(2.95).all()
    report = {'source':SOURCE, 'mirror':MIRROR, 'processing':PROCESSING,
              'sources_json_sha256':digest(DIR / 'sources.json'), 'outputs':{}}
    for split, (start,end) in UTC_BOUNDS.items():
        a,b = [pd.Timestamp(v).value//1_000_000 for v in (start,end)]
        selected = events.loc[(events.t >= a) & (events.t < b)].reset_index(drop=True)
        assert selected.t.is_monotonic_increasing and len(selected) > 0
        table = pa.Table.from_pandas(selected, preserve_index=False)
        metadata = {b'source':SOURCE.encode(), b'mirror':MIRROR.encode(),
                    b'processing':PROCESSING.encode(),b'start_inclusive_utc':start.encode(),
                    b'end_exclusive_utc':end.encode()}
        path = DIR / f'{split}.parquet'
        pq.write_table(table.replace_schema_metadata(metadata), path, compression='zstd')
        assert pq.read_table(path).equals(table)
        report['outputs'][path.name] = dict(start_utc=start, end_exclusive_utc=end,
                                            rows=len(selected),sha256=digest(path))
        print(f'Wrote and verified {path.name}')
    (DIR / 'provenance.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__=='__main__':
    run()
