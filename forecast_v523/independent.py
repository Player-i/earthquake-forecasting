"""Standalone V5.23 point audit using a separate public extraction of USGS records.

Read published observation counts and archived ComCat hits directly, without
the primary decoder or scoring code. This checks arithmetic on the same
physical products, not an independent holdout or an audit of USGS itself.
"""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from math import exp, expm1, fsum, isclose, log, log1p
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'v5.23'
DAY = 86_400_000
PINS = {
    'versions_qc.csv.gz': 'af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65',
    'scored.csv.gz': '4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e',
}


def records(folder, name, versions):
    path = folder / name
    if sha256(path.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f'Changed public table {name}')
    with gzip.open(path, 'rt', newline='') as f:
        rows = csv.reader(f)
        fields = next(rows)
        if fields[0] != 'vid':
            raise ValueError('Unknown table schema')
        for row in rows:
            if row[0] in versions:
                yield dict(zip(fields, row, strict=True))


def probability(threshold, count, elapsed, start):
    """Integrate over K via the Gamma posterior Laplace transform."""
    rate = 2 + log1p(20*elapsed)
    exposure = log1p(7/(start+.05))
    shape = count + {3: .25, 4: .025}[threshold]
    return -expm1(-shape * log1p(exposure/rate))


def logscore(prob, hit):
    if not 0 <= prob <= 1:
        raise ValueError('Invalid probability')
    p = min(1-1e-6, max(1e-6, prob))
    return log(p) if hit else log1p(-p)


def points(data, manifest):
    starts = {}
    with manifest.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['status'] != 'ok':
                continue
            t = int(row['t0'])
            day = datetime.fromtimestamp(t/1000, timezone.utc).date().isoformat()
            if '2024-12-01' <= day < '2025-12-01':
                panel = 'early'
            elif '2026-01-01' <= day < '2026-10-01':
                panel = 'test'
            elif '2025-12-01' <= day < '2026-01-01':
                continue
            else:
                raise ValueError('Off-calendar version')
            if row['vid'] in starts:
                raise ValueError('Repeated version')
            starts[row['vid']] = panel, t
    predicted, seen = {}, set()
    for v in records(data, 'versions_qc.csv.gz', starts):
        vid = v['vid']
        _, t = starts[vid]
        main, end = float(v['ms_time']), float(v['cat_end'])
        if (v['event'] in seen or v['source'] != 'us' or
                not main < end <= int(v['creation_time']) <= int(v['update_time']) < t):
            raise ValueError('Repeated or out-of-order release')
        seen.add(v['event'])
        obs = json.loads(v['obs'])
        for m in (3,4):
            n, = (a['count'] for a in obs if a['magnitude'] == m)
            predicted[vid, m] = probability(m, n, (end-main)/DAY, (t-main)/DAY)
    if len(predicted) != 2*len(starts):
        raise ValueError('Incomplete observation archive')
    out = {(panel,m): [] for panel in ('early','test') for m in (3,4)}
    for r in records(data, 'scored.csv.gz', starts):
        if (r['kind'], r['label'], r['above_main']) != ('issued','1 Week','False'):
            continue
        m = float(r['mag'])
        if m not in (3,4):
            continue
        vid = r['vid']
        panel, t = starts[vid]
        n = int(r['N'])
        if (n < 0 or r['complete'] != 'True' or int(r['t0']) != t or
                int(r['t1']) != t+7*DAY or int(r['hit']) != int(n>0)):
            raise ValueError('Unauditable verification')
        out[panel,m].append((logscore(predicted.pop((vid,m)), n>0),
                             logscore(float(r['prob']), n>0)))
    if predicted:
        raise ValueError('Missing verification rows')
    for key, rows in out.items():
        n = len(rows)
        delta = fsum(a-b for a,b in rows)
        yield key, dict(delta_nats=delta, gain=exp(delta/n),
                        ceiling=exp(-fsum(b for _,b in rows)/n))


def audit(data, folder=RESULTS):
    with (folder/'summary.csv').open(newline='') as f:
        summary = list(csv.DictReader(f))
    for (panel,m), values in points(data,folder/'manifest.csv'):
        row, = (r for r in summary if r['model']=='gamma' and r['panel']==panel
                and float(r['threshold'])==m)
        for name, value in values.items():
            if name == 'ceiling' and name not in row:
                continue
            if not isclose(float(row[name]), value, rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError(f'Failed {panel} M{m} {name}')
        print(panel, m, values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--folder', type=Path, default=RESULTS)
    args = parser.parse_args()
    audit(args.data_dir, args.folder)
