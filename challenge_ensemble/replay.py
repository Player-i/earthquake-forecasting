"""Reconstruct the SCEDC rival mixtures and ceilings using only Python."""

import argparse
import csv
import hashlib
import io
from decimal import Context, Decimal as D, localcontext
from pathlib import Path

from .bounds import ONE, PREC, ZERO, optimize

RESULTS = Path(__file__).resolve().parents[1] / 'results'
FILES = {
    'v5.10/comparison': '7876b216f9858c4f4c98425920e18eec83bff706c447a3559cc90d3a430275e5',
    'forecast_external/transfer': '372c479882cb21a2d9db9446d783944f335eb6eb67282d13263dfef7151f22cb',
    'forecast_external/deep': '35ce2c5de57885393204e7fdd25b0600a40d95c0ba23c84a3621de8a78466629',
}
TASKS = ('SCEDC_20', 'SCEDC_25', 'SCEDC_30')
ETAS = ('adaptive', 'adaptive_online', 'regional', 'regional_online', 'supplied', 'supplied_online')
DEEP = ('deep', 'deep_online')
WINDOWS = {'2020-25': slice(0, 74), '2026-Jan-Nov': slice(74, 86),
           '2026-Nov': slice(85, 86), 'combined': slice(0, 86)}


def records(name, root):
    raw = (root / name / 'blocks.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise ValueError(f'Unexpected block file digest in {name}')
    result = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        key = (row.pop('dataset'), D(row.pop('start')), D(row.pop('end')))
        vals = {k: D(v) for k, v in row.items()}
        if key in result or not all(v.is_finite() for v in vals.values()):
            raise ValueError('Duplicate block or nonfinite input')
        result[key] = vals
    return result


def inputs(root=RESULTS):
    old, new, deep = (records(name, root) for name in FILES)
    edges = [*range(14244, 16436, 30), *range(16436, 16737, 30), 16740, 16770]
    panels = {}
    for task in TASKS:
        panel = []
        for i, (start, end) in enumerate(zip(edges, edges[1:])):
            key = task, start, end
            row = (old if i < 74 else new).pop(key)
            if row['events'] < 0 or row['events'] != int(row['events']):
                raise ValueError('Invalid count')
            if task == 'SCEDC_30':
                other = deep.pop(key)
                if other['events'] != row['events']:
                    raise ValueError('Unmatched M3 event count')
                row.update({name: other[name] for name in DEEP})
            panel.append(dict(row, start=start, end=end))
        panels[task] = panel
    if old or new or deep:
        raise ValueError('Surplus blocks')
    return panels


def sequential(scores, share):
    """One likelihood per joint block. Return scores and *prior* weights."""
    k = len(scores[0])
    weights = (ONE / k,) * k
    history = []
    for row in scores:
        m = max(row)
        parts = [w * (x - m).exp() for w, x in zip(weights, row, strict=True)]
        total = sum(parts)
        history.append((m + total.ln(), weights))
        weights = tuple((ONE - share) * p / total + share / k for p in parts)
    return history


def evaluate(task, panel, experts):
    k = len(experts)
    key = dict(dataset=task, pool=k)
    scores = [tuple(row[name] for name in experts) for row in panel]
    fixed_share = sequential(scores, ONE / 12)
    bayes = sequential(scores, ZERO)
    blocks = []
    for row, xs, (share_ll, priors), (bayes_ll, _) in zip(
            panel, scores, fixed_share, bayes, strict=True):
        blocks.append(dict(
            **key, start=row['start'], end=row['end'], events=row['events'],
            v510=row['v510'], repeat=row['repeat'], share=share_ll, bayes=bayes_ll,
            oracle=max(xs), winner=experts[xs.index(max(xs))],
            **{'prior_' + name: p for name, p in zip(experts, priors)}))

    summary = []
    for window, ix in WINDOWS.items():
        rows = blocks[ix]
        n = sum(r['events'] for r in rows)
        totals = [sum(x) for x in zip(*scores[ix])]
        best = max(totals)
        w, low, high = optimize(scores[ix])
        rivals = dict(best=best, share=sum(r['share'] for r in rows),
                      bayes=sum(r['bayes'] for r in rows), constant_upper=high,
                      oracle=sum(r['oracle'] for r in rows))
        if max(best, low) > high or max(rivals.values()) > rivals['oracle'] + D('1e-30'):
            raise ArithmeticError('Invalid oracle or constant-mixture ceiling')
        item = dict(**key, window=window, events=n, blocks=len(rows),
                    quiet=sum(r['events'] == 0 for r in rows),
                    best_expert=experts[totals.index(best)], **rivals,
                    constant_lower=low, **{'w_' + name: v for name, v in zip(experts, w)})
        for name in ('v510', 'repeat'):
            value = sum(r[name] for r in rows)
            item[name] = value
            for rival, ll in rivals.items():
                item[f'{name}_vs_{rival}'] = ((value - ll) / n).exp()
            for label, sign in (('wins', 1), ('ties', 0), ('losses', -1)):
                item[f'{name}_{label}'] = sum(
                    r[name].compare(r['oracle']) == sign for r in rows)
        summary.append(item)
    return blocks, summary


def render(rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def build():
    blocks, summary = [], []
    with localcontext(Context(prec=PREC)):
        for task, panel in inputs().items():
            pools = (ETAS, ETAS + DEEP) if task == 'SCEDC_30' else (ETAS,)
            for experts in pools:
                ledger, outputs = evaluate(task, panel, experts)
                blocks.extend(ledger)
                summary.extend(outputs)
    # This ledger is for inspection. The summary always uses unrounded scores.
    for row in blocks:
        for field in row:
            if field.startswith('prior_') or field in ('share', 'bayes'):
                row[field] = format(row[field], '.16g')
    return {'summary.csv': render(summary), 'blocks.csv': render(blocks)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path, help='Write to a new directory instead of verifying')
    args = parser.parse_args()
    files = build()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, raw in files.items():
            (args.write / name).write_bytes(raw)
    else:
        for name, raw in files.items():
            if (RESULTS / 'challenge_ensemble' / name).read_bytes() != raw:
                raise ValueError(f'Mismatch in {name}')
        print('Matched 344 pooled block records and 16 summaries, including all ceilings.')
