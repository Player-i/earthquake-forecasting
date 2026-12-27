"""Replay the paired M3 rankings from the stored block tables without PyTorch."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .deep_likelihood import calibrated


RIVALS = ('adaptive', 'adaptive_online', 'regional', 'regional_online',
          'supplied', 'supplied_online', 'deep', 'deep_online')
FIELDS = ('events', 'v510', 'repeat', *RIVALS)
KEY = ('start', 'end', 'events')


def _reader(path):
    with path.open(newline='') as file:
        return [{k: float(v) for k, v in row.items() if k != 'dataset'}
                for row in csv.DictReader(file) if row['dataset'] == 'SCEDC_30']


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(deep, history, transfer):
    left = _reader(history) + _reader(transfer)
    right = _reader(deep)
    if len(right) != 86 or len(left) != 86:
        raise ValueError('Expected 74 earlier and 12 later intervals')
    boundaries = np.r_[np.arange(14244.,16436.,30.), 16436.+np.arange(0.,301.,30.),
                       16740.,16770.]
    for i, (a, b) in enumerate(zip(left, right)):
        if (any(a[k] != b[k] for k in KEY) or a['start'] != boundaries[i]
                or a['end'] != boundaries[i+1] or a['events'] < 0
                or not a['events'].is_integer()):
            raise ValueError(f'Unmatched panel or invalid count at row {i}')
        if set(b).difference(KEY) != {'deep', 'deep_online', 'deep_exposure', 'deep_scale'}:
            raise ValueError('Unrecognized challenger score schema')
        a.update(b)
    values = np.array([[r[k] for k in FIELDS] for r in left])
    mass = np.array([r['deep_exposure'] for r in left])
    if not np.isfinite(values).all() or not (np.isfinite(mass) & (mass > 0.)).all():
        raise ValueError('Invalid challenge scores')
    if values[:74, 0].sum() != 1050 or values[74:, 0].sum() != 169:
        raise ValueError('Wrong M3 observation counts')
    s, updated = calibrated(values[:,0], values[:,-2]+mass, mass)
    np.testing.assert_allclose(s, [r['deep_scale'] for r in left], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(updated, values[:,-1], atol=1.e-10, rtol=0.)
    return values


def _gain(totals):
    rivals = totals[...,3:]
    n = totals[...,0,None]
    if (n <= 0).any():
        raise ValueError('No reports in a resampled panel')
    ratios = np.exp((totals[...,1,None]-rivals)/n)
    return np.concatenate([ratios, ratios.min(axis=-1, keepdims=True)], axis=-1)


def intervals(values, width):
    groups = np.add.reduceat(values, np.arange(0,len(values),width), axis=0)
    ix = np.random.default_rng(1).integers(len(groups), size=(2000,len(groups)))
    return np.percentile(_gain(groups[ix].sum(axis=1)), [2.5,97.5], axis=0).T


def summarize(values):
    rows = []
    for label, panel in [('2020-25', values[:74]), ('2026-Jan-Nov', values[74:]),
                         ('2026-Nov', values[-1:])]:
        x = panel.sum(axis=0)
        scores = x[3:]
        best = RIVALS[int(scores.argmax())]
        all_scores = np.r_[scores, scores.max()]
        intervals_by_size = {w: intervals(panel,w) for w in (1,6)} if label == '2020-25' else {}
        for i, ref in enumerate((*RIVALS, 'best_of_eight')):
            diff = x[1]-all_scores[i]
            item = dict(dataset='SCEDC_30', window=label, events=int(x[0]),
                        reference=ref, best_rival=best, v510_nats=x[1],
                        rival_nats=all_scores[i], gain=np.exp(diff/x[0]),
                        repeat_gain=np.exp((x[2]-all_scores[i])/x[0]))
            for group in (1,6):
                pair = intervals_by_size[group][i] if group in intervals_by_size else ('','')
                item[f'low_{30*group}d'], item[f'high_{30*group}d'] = pair
            rows.append(item)
    return rows


def report(directory, history, transfer, check=False):
    data = directory/'blocks.csv'
    manifest = json.loads((directory/'manifest.json').read_text())
    for name in ('blocks.csv','training.json'):
        if _hash(directory/name) != manifest['outputs'][name]:
            raise ValueError(f'Unexpected digest in {name}')
    rows = summarize(paired(data, history, transfer))
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    summary = directory/'summary.csv'
    if check:
        with summary.open(newline='') as file:
            recorded = list(csv.DictReader(file))
        for item, stored in zip(rows, recorded, strict=True):
            for key, val in item.items():
                if isinstance(val, str):
                    if val != stored[key]:
                        raise ValueError('Changed summary label')
                else:
                    np.testing.assert_allclose(val, float(stored[key]), rtol=1.e-12, atol=1.e-12)
        print('Matched all 86 M3 blocks, both count paths and 27 summary rows.')
    else:
        summary.write_text(buff.getvalue())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('transfer', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    report(args.directory, args.history, args.transfer, args.check)
