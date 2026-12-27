"""Read-only audit of saved forward selection and point scores, using only stdlib.

Run python -m globalbench.audit after scoring. This checks the recorded forecasts
and outcomes, without refitting models, reconstructing catalogs, or resampling.
"""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'results' / 'globalbench'
ISSUES = DATA.parent / 'oaf'
ARMS = 'ABCDEFK'
ROUNDS = [f'r{i:02}' for i in range(1, 13)]
FOLDS = [2009, 2011, 2013, 2015]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, folder=DATA):
    with (folder / (name + '.csv')).open(newline='') as stream:
        yield from csv.DictReader(stream)


def indexed(name, folder=DATA):
    rows = {}
    for row in read(name, folder):
        key = row['id']
        require(key and key not in rows, f'{name}: invalid or duplicate ID {key}')
        rows[key] = row
    return rows


def binary(value):
    require(float(value) in (0, 1), f'Nonbinary outcome {value}')
    return int(float(value))


def probability(value):
    p = float(value)
    require(0 <= p <= 1, f'Bad probability {value}')
    return p


def loss(p, y):
    p = min(1 - 1e-6, max(1e-6, p))
    return -math.log(p) if y else -math.log1p(-p)


def compare(row, expected, tag):
    for k, value in expected.items():
        if isinstance(value, bool):
            ok = str(value) == row[k]
        else:
            ok = math.isclose(float(row[k]), value, abs_tol=1e-12, rel_tol=1e-12)
        require(ok, f'{tag} {k}: recorded {row[k]}, computed {value}')


def replay(train):
    expected = {key: binary(row['y']) for key, row in train.items() if int(row['year']) >= 2009}
    data = {arm: {} for arm in ARMS}
    for row in read('forward'):
        arm, key = row['arm'], row['id']
        fold = int(row['fold'])
        require(key in expected and key not in data[arm], f'{arm} invalid forward ID {key}')
        require(fold in FOLDS and int(train[key]['year']) in (fold, fold+1), f'Wrong fold {key}')
        data[arm][key] = (fold, [probability(row[k]) for k in ['base'] + ROUNDS])
    saved = json.loads((DATA / 'weights.json').read_text())['weights']
    require(set(saved) == set(ARMS), 'Weight arms differ')
    trace = list(read('rounds'))
    records = {(r['arm'], r['proposal']): r for r in trace}
    require(len(records) == len(trace) == 12 * len(ARMS), 'Invalid round count')
    for arm, rows in data.items():
        require(rows.keys() == expected.keys(), f'{arm} forward coverage')
        folds = {f: [] for f in FOLDS}
        for i, (fold, _) in enumerate(rows.values()):
            folds[fold].append(i)
        require(all(folds.values()), f'{arm} missing fold')
        y = [expected[key] for key in rows]
        n = len(y)
        current = [v[0] for _, v in rows.values()]
        initial = math.fsum(map(loss, current, y))/n
        weights = {'base': 1.0}
        for j, name in enumerate(ROUNDS, 1):
            previous = list(map(loss, current, y))
            trial = [v[j] for _, v in rows.values()]
            best, step, chosen = 0., 0., current
            for s in (1/8, 1/4, 1/2, 3/4):
                if weights['base'] * (1-s) < 1/64:
                    continue
                mixed = [a + s*(b-a) for a, b in zip(current, trial)]
                gains = [a-b for a, b in zip(previous, map(loss, mixed, y))]
                trimmed = (math.fsum(gains) - max(gains))/(n-1)
                if trimmed < .00025 or trimmed <= best:
                    continue
                by_fold = [math.fsum(gains[i] for i in idx) for idx in folds.values()]
                if sum(g < 0 for g in by_fold) > 1 or min(sum(by_fold[:2]), sum(by_fold[2:])) <= 0:
                    continue
                if math.fsum((b-a)*(b+a-2*t) for a, b, t in zip(current, mixed, y)) > 0:
                    continue
                best, step, chosen = trimmed, s, mixed
            current = chosen
            weights = {k: w*(1-step) for k, w in weights.items()}
            weights[name] = step
            compare(records[arm, name], dict(round=j, step=step, trimmed=best, initial_loss=initial,
                    loss=math.fsum(map(loss, current, y))/n,
                    brier=math.fsum((p-t)**2 for p, t in zip(current, y))/n), arm + name)
        require(weights == saved[arm], f'{arm} mixture differs: {weights}')
        for name in ROUNDS:
            compare(records[arm, name], {'final_weight': weights[name]}, arm + name)
        print(f'{arm} matched {n} forward IDs and 12 rounds. Weights',
              {k: w for k, w in weights.items() if w})


def estimates(rows, model, ref):
    y = [r['y'] for r in rows]
    p = [probability(r[model]) for r in rows]
    a = list(map(loss, p, y))
    b = list(map(loss, (probability(r[ref]) for r in rows), y))
    n = len(y)
    m, baseline = math.fsum(a)/n, math.fsum(b)/n
    gains = [j-i for i, j in zip(a, b)]
    return dict(n=n, events=sum(y), expected=math.fsum(p), blocks=len({r['block'] for r in rows}),
                loss=m, ref_loss=baseline, factor=baseline/m, loss_reduction=1-m/baseline,
                gain_nats=baseline-m, brier=math.fsum((v-t)**2 for v, t in zip(p, y))/n,
                worst=max(a), under5=sum(v > -math.log(.05) for v in a),
                nats_event=math.fsum(g for g, t in zip(gains, y) if t),
                nats_quiet=math.fsum(g for g, t in zip(gains, y) if not t),
                drop_best=(math.fsum(gains)-max(gains))/(n-1), goal_met=m <= .01*baseline)


def panels(test, issued):
    forecasts = indexed('forecasts')
    labels = indexed('labels')
    require(test.keys() == forecasts.keys() == labels.keys(), 'Global ID mismatch')
    for key, row in forecasts.items():
        date = datetime.fromtimestamp(int(test[key]['ms_time']) / 1000, timezone.utc)
        require(date.year == int(row['year']) == int(test[key]['year']) and 2017 <= date.year <= 2021,
                f'Wrong test year {key}')
        compare(row, {k: float(test[key][k]) for k in ('ms_time', 'mag', 't0', 't1')}, key)
        row.update(y=binary(labels[key]['y']), block=(date.year, (date.month-1)//3))
    global_rows = list(forecasts.values())
    pairs = []
    for arm in ARMS:
        base, adj = arm+'_base', arm+'_adjusted'
        pairs.extend([(arm, base), (adj, base), (arm, adj)])
        if arm != 'A':
            pairs.append((arm, 'A'))
    pairs.extend([('B_base', 'A_base'), ('C_base', 'A_base'), ('C', 'B'), ('F', 'C'), ('K', 'A_base')])
    yield 'global', 'all', global_rows, pairs
    yield 'global', 'M4.95+', [r for r in global_rows if float(r['mag']) >= 4.95], pairs
    for year in range(2017, 2022):
        yield 'global', str(year), [r for r in global_rows if int(r['year']) == year], pairs

    controls, outcomes = indexed('controls', ISSUES), indexed('labels', ISSUES)
    ids = {key for key, row in indexed('issues', ISSUES).items() if float(row['n3']) >= 1}
    cases = indexed('issued_cases')
    require(len(ids) == 47 and issued.keys() == ids == cases.keys(), 'Issued ID mismatch')
    for key, row in issued.items():
        row.update(y=binary(outcomes[key]['y4']), USGS=probability(controls[key]['p4']))
        compare(cases[key], {k: float(v) for k, v in row.items() if k not in ('id', 'split')}, key)
        require(row['split'] == cases[key]['split'], f'Wrong split {key}')
        row['block'] = key
    old = list(issued.values())
    pairs = [(k, 'USGS') for k in ('K', 'ETAS', 'learned', 'K_base', 'K_adjusted')]
    pairs.extend([('K', 'ETAS'), ('K', 'K_base')])
    yield 'issued', 'all', old, pairs
    yield 'issued', 'earlier', [r for r in old if r['split'] == 'dev'], pairs
    yield 'issued', 'later', [r for r in old if r['split'] == 'test'], pairs
    yield 'issued', '48h', [r for r in old if float(r['age']) == 2], pairs


def main():
    scores = list(read('scores'))
    table = {tuple(r[k] for k in ('panel', 'subset', 'model', 'ref')): r for r in scores}
    require(len(table) == len(scores), 'Repeated comparisons')
    train, test, issued = (indexed(k) for k in ('train', 'test', 'issued'))
    count = len(train) + len(test) + len(issued)
    require(len(train.keys() | test.keys() | issued.keys()) == count, 'Overlapping panels')
    print(f'{count} distinct IDs, train {len(train)}, test {len(test)}, issued {len(issued)}')
    replay(train)
    passed = 0
    for panel, subset, rows, pairs in panels(test, issued):
        for model, ref in pairs:
            key = panel, subset, model, ref
            result = estimates(rows, model, ref)
            compare(table.pop(key), result, key)
            passed += result['goal_met']
            if subset == 'all' and (ref == model+'_base' or ref == 'USGS'):
                print(f"{panel} {model} / {ref} n={len(rows)} events={result['events']} "
                      f"loss={result['loss']:.9f} ref={result['ref_loss']:.9f} "
                      f"factor={result['factor']:.6f} goal={result['goal_met']}")
    require(not table, 'Unexpected comparison rows')
    print(f"Verified {len(scores)} rows of point estimates. Goal met in {passed}. Bootstrap excluded.")


if __name__ == '__main__':
    main()
