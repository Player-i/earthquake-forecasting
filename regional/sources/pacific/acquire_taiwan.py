"""Rebuild CWA Taiwan GDMS ML >= 2.95 from pinned catalog exports. Requires pyarrow."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


COMMIT = 'd6fd490d98cbe60e35d5219c1cc06811c002d3d9'
BASE = 'https://raw.githubusercontent.com/jimmymochi/taiwan-seismicity-analysis/' + COMMIT
SPLITS = {'train': (2000, 2017), 'test': (2017, 2026)}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SCHEMA = pa.schema([
    ('id', pa.string()), ('t', pa.int64()), ('lat', pa.float64()),
    ('lon', pa.float64()), ('depth', pa.float64()), ('mag', pa.float64()),
])
SHA256 = {
    'GDMS_2000-2001.csv': '57e2984a42857216215b1879b0a35f8d930aa3b41457128168b177c9be3293de',
    'GDMS_2002-2003.csv': '1e8b4ba25d34b8a8c2691e4fe7f19925a60960d510f17aee19d74910ac9dbb22',
    'GDMS_2004-2005.csv': '0db854e909c9b23b92c38dca1cb4d76ef17816279d66d2c2f927b93ab063c246',
    'GDMS_2006-2007.csv': '522f4e734493855c82cc6ae7184dc803e5de6406af62b3ef694287eda1ff9d20',
    'GDMS_2008-2010.csv': 'afaf3b6de5e01beb464feac9d3ce3c9a2d64e29d4358205e3d8abac1c00742d6',
    'GDMS_2011.csv': '89e2aa6f7e608ad56322b78fff2beac18d03f33bd011f59a015f0d07cca3aa2c',
    'GDMS_2012-2013.csv': 'ddf0283344cb3bea7a788acffca0fa632f427364f89d0691e12b391014617f6f',
    'GDMS_2014-2015.csv': 'c3f7eb7a9fca3df289623b1b51dc36fb1f588fecc6cc6f4d5cffccadc3f03bec',
    'GDMS_2016-2017.csv': '815a81e3a1b2f30ebab5ef43a2b8a0813eef58fee14f77dda621897d7e10baab',
    'GDMS_2018-2019.csv': '51b691ff760f9127e74f7489e7de2bd8bca5975931d3c6a90fc79630a2974b21',
    'GDMS_2020-2021.csv': 'b9a8a6cb7efae8d56435dee933b01b44fc74e16b326b1e205c3888af326f1a82',
    'GDMS_2022-2023.csv': '7c48ed09c02be831bc0c15fb2ef228a1fff210f2594e1c6f3a44f349b0f8a3e1',
    'GDMS_2024-2025.csv': '5c7bd4c5500565778ca2c55e77bade64744ef7de6fb1f25662d7e5cc07ffc310',
    '資料索引.md': '2ef5a367b327ead332eed31852c295f278078e8fd1b43e73fc14f86dde3f6ed5',
}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(raw: Path, name: str) -> tuple[Path, str]:
    path = raw / name
    url = BASE + '/' + urllib.parse.quote('地震目錄/' + name)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != SHA256[name]:
            raise ValueError(f'Unexpected download digest for {name}')
        path.write_bytes(contents)
    if file_hash(path) != SHA256[name]:
        raise ValueError(f'Unexpected cached file digest for {path}')
    return path, url


def read_rows(path: Path, first: int, end: int):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader)[:6] != ['date', 'time', 'lat', 'lon', 'depth', 'ML']:
            raise ValueError(f'Unexpected header in {path}')
        for ordinal, row in enumerate(reader, start=1):
            date, time, lat, lon, depth, ml = row[:6]
            if not first <= int(date[:4]) < end or float(ml) < 2.95:
                continue
            origin = datetime.fromisoformat(date + 'T' + time + '+00:00')
            delta = origin - EPOCH
            if delta.microseconds % 1000:
                raise ValueError('Origin time cannot be expressed in integer milliseconds')
            t = (86400 * delta.days + delta.seconds) * 1000 + delta.microseconds // 1000
            lat, lon, depth, mag = map(float, (lat, lon, depth, ml))
            if not (21 <= lat <= 26 and 119 <= lon <= 123 and 0 <= depth <= 70 and 2.95 <= mag <= 10):
                raise ValueError(f'Outside stated bounds in {path} at record {ordinal}')
            yield {
                'id': f'cwa:{path.stem}:{ordinal:06d}',
                't': t, 'lat': lat, 'lon': lon, 'depth': depth, 'mag': mag,
            }


def acquire(out: Path, split: str) -> None:
    raw = out / 'raw'
    raw.mkdir(exist_ok=True, parents=True)
    first, end = SPLITS[split]
    records = []
    inputs = {}
    for name, sha256 in SHA256.items():
        if name.endswith('.csv'):
            years = name[5:-4].split('-')
            if int(years[-1]) < first or int(years[0]) >= end:
                continue
        path, url = fetch(raw, name)
        inputs[name] = {'url': url, 'sha256': sha256}
        if name.endswith('.csv'):
            records.extend(read_rows(path, first, end))
    records.sort(key=lambda r: (r['t'], r['id']))
    if len({(r['t'], r['lat'], r['lon'], r['depth'], r['mag']) for r in records}) != len(records):
        raise ValueError('Duplicate origin, coordinates, depth and magnitude')
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    parquet = out / f'{split}.parquet'
    pq.write_table(table, parquet, compression='zstd')
    if not pq.read_table(parquet).equals(table):
        raise ValueError(f'Parquet verification failed for {parquet}')
    manifest = {
        'network': 'Taiwan CWA GDMS', 'mirror_commit': COMMIT,
        'start_utc_inclusive': f'{first}-01-01T00:00:00Z',
        'end_utc_exclusive': f'{end}-01-01T00:00:00Z',
        'minimum_ML_inclusive': 2.95, 'source_bounds': {
            'lat_deg_N': [21, 26], 'lon_deg_E': [119, 123], 'depth_km': [0, 70]},
        'inputs': inputs, 'output': parquet.name, 'rows': table.num_rows,
        'sha256': file_hash(parquet), 'pyarrow': pa.__version__,
    }
    (out / f'{split}.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                                        encoding='utf-8')
    print(parquet, 'verified', table.num_rows, 'rows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--split', choices=['train', 'test', 'both'], default='both')
    args = cli.parse_args()
    for name in SPLITS if args.split == 'both' else [args.split]:
        acquire(args.output, name)
