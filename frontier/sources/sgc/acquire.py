"""Rebuild the Santander SGC regional split, verifying each raw CSV before use."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

BASE = Path(__file__).resolve().parent
REV = '6ce3a9c766b04fab31108da97743e8523611fd0c'
ROOT = f'https://raw.githubusercontent.com/H1RodriguezQ/sismos-santander/{REV}/data/raw/'
PINS = {
    'sgc_1993_2018.csv': '9a5a814dd4f97922f3df15f2d4e6c675b6e5a1bdd54893c9fdd2dfdc2920385f',
    'sgc_2018_hoy.csv': '6db7553fad3120921e902f6865985ad708804e551cefc41d44dc2686a027a0b2',
}
SPLITS = [('train', '2000-01-01', '2017-01-01'), ('test', '2017-01-01', '2026-01-01')]


def read_source(name):
    path = BASE / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(ROOT + name, timeout=120) as stream:
            raw = stream.read()
    if sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f'Unexpected source SHA-256 for {name}')
    if not path.exists():
        path.write_bytes(raw)
    records = pd.read_csv(path, low_memory=False)
    records['id'] = 'sgc:' + path.stem + ':' + (records.index + 2).astype(str)
    return records


def main():
    old = read_source('sgc_1993_2018.csv')
    old['dt'] = pd.to_datetime(old.FECHA + ' ' + old.HORA_UTC, utc=True, format='ISO8601')
    old['mag'] = old['MAGNITUD Mw'].fillna(old['MAGNITUD Ml'])
    old = old.rename(columns={'LATITUD (grados)': 'lat', 'LONGITUD (grados)': 'lon',
                              'PROFUNDIDAD (Km)': 'depth'})
    new = read_source('sgc_2018_hoy.csv').rename(columns={'prof_km': 'depth'})
    new['dt'] = pd.to_datetime(new.fecha_hora_utc, utc=True, format='ISO8601')
    boundary = pd.Timestamp('2018-03-01', tz='UTC')
    assert old.dt.max() < boundary <= new.dt.min()
    columns = ['id', 'dt', 'lat', 'lon', 'depth', 'mag']
    all_events = pd.concat([old[columns], new[columns]], ignore_index=True)
    assert all_events.dt.notna().all()
    keep = all_events.mag.ge(2.95) & all_events.depth.between(-5, 700)
    all_events['t'] = all_events.dt.astype('datetime64[ms, UTC]').astype('int64')
    for tag, start, end in SPLITS:
        in_split = (all_events.dt >= start) & (all_events.dt < end)
        frame = all_events.loc[keep & in_split, ['id', 't', 'lat', 'lon', 'depth', 'mag']]
        frame = frame.sort_values(['t', 'id'], ignore_index=True)
        assert frame.id.is_unique and frame.notna().all().all()
        target = BASE / f'{tag}.parquet'
        frame.to_parquet(target, index=False)
        print(tag, len(frame), sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
