"""Build the fixed inland INPRES history, with an optional separate assessment release."""
import argparse
from datetime import timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

REVISION = 'd8f0e7cd2f272e1b3a71bfd2513a6f79f4908374'
SOURCE = f'https://raw.githubusercontent.com/Sismos-Argentina/inpres-sismos/{REVISION}/data/sismos.csv'
DIGEST = '04201ffb02d0e71e3f6cb6c7ddb46fa0abc93d99f57535b6c0525b220f554677'
ART = timezone(timedelta(hours=-3))
START_MS, CUT_MS, STOP_MS = 946684800000, 1483228800000, 1767225600000
KEYS = ['t', 'lat', 'lon', 'depth', 'mag']


def download():
    with urlopen(SOURCE, timeout=120) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError('INPRES mirror file failed SHA-256 check')
    return raw


def catalog(raw, release):
    a = pd.read_csv(BytesIO(raw), dtype=str)
    local = pd.to_datetime(a.fecha + ' ' + a.hora, format='%d/%m/%Y %H:%M:%S', errors='coerce')
    utc = local.dt.tz_localize(ART).dt.tz_convert('UTC')
    t = utc.dt.as_unit('ms').astype('int64')
    if release == 'train':
        lower, upper = START_MS, CUT_MS
    elif release == 'test':
        lower, upper = CUT_MS, STOP_MS
    else:
        raise ValueError('Invalid release')
    a = a.loc[(t >= lower) & (t < upper)].copy()
    b = pd.DataFrame({'t': t.loc[a.index]})
    for field, src in [('lat', a.latitud), ('lon', a.longitud), ('mag', a.magnitud),
                       ('depth', a.profundidad.str.split().str[0])]:
        b[field] = pd.to_numeric(src, errors='coerce').astype('float64')
    b = b[b.lat.between(-36, -21) & b.lon.between(-70, -62) &
          b.depth.between(-5, 700) & (b.mag >= 2.95)]
    b = b.drop_duplicates(KEYS).sort_values(KEYS).reset_index(drop=True)
    b['id'] = ['inpres-' + sha256(('|'.join(map(str, row))).encode()).hexdigest()[:24]
               for row in b[KEYS].itertuples(index=False, name=None)]
    if not b.id.is_unique or b[KEYS].isna().any().any():
        raise ValueError('Invalid event table')
    return b[['id'] + KEYS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--release', choices=('train', 'test', 'both'), default='train')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = download()
    for release in (['train', 'test'] if args.release == 'both' else [args.release]):
        catalog(data, release).to_parquet(args.out / f'{release}.parquet', index=False)


if __name__ == '__main__':
    main()
