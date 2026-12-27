"""Metadata-only independent search for unused Oct 2026 USGS issues.

The official archive search never asks for verification targets. Only mainshock
OAF discovery, product metadata and authenticated original issue files are read.
No probabilities, event targets, score, or learned values enter the ledger.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import pandas as pd

from forecast_v523.fetch import API, check, products
from forecast_v523.download import download, fetch
from forecast_v523.decoder import read
from forecast_v523.replay import read_file
from forecast_v523.labels import angle, checked
from forecast_v555.cohort import geom, overlap
from forecast_v551.cohort import PINS, WEEKS, DAY
from forecast_v559.cohort import SCREEN_PINS
from forecast_v531.cohort import aliases

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp('2026-10-03').value // 10**6
UPDATE_START = START - DAY
UPDATE_END = pd.Timestamp('2026-10-21').value // 10**6
END = pd.Timestamp('2026-11-12T08:00').value // 10**6
# All manifests and reservation screens that existed before this audit.
RESERVATION_PINS = {
    'results/v5.23/manifest.csv': '9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60',
    'results/v5.24/manifest.csv': '0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269',
    'results/v5.31/manifest.csv': '93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88',
    'results/v5.32/manifest.csv': '9e54919e76de5f92c52364e64d70101680c8aaf8d2e96974c396c32674526813',
    'results/v5.35/manifest.csv': 'f422f693c96b1ae0e55290276881adca8cb28f0b793da45986a2e61cafdb600b',
    'results/v5.36/manifest.csv': '8a70ad3621ab1d99f30c7e971f709b25fb1cfc96d5b262d64af391d6a82e6aa6',
    'results/v5.38/manifest.csv': '8a224c690eca0a4e54d90a12872cedfef0c32461aeeec0d26798b8ff574a003a',
    'results/v5.39/manifest.csv': '622524dbf5e4f7a02705822b2ab0622638d302cdb06b2262df1ce5cdfc383ce5',
    'results/v5.40/manifest.csv': '3a9d9e474e3e88c62bf6eb98b5859c001bc61710de8804fe25485952520a96ac',
    'results/v5.41/manifest.csv': 'd7e83305fe19d754ebb73f0fc4f36ab5791faabb59ebfa4ed97c2bc7738e65dd',
    'results/v5.42/manifest.csv': '1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8',
    'results/v5.43/manifest.csv': '53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327',
    'results/v5.44/manifest.csv': 'e672ea84cb8b09752a9519f98bb00977d60bbff40497b88fe7c08e8a70079e44',
    'results/v5.45/manifest.csv': '0d4bf1ed36f6485808a3930dc39f2a0de4ffbe30baf6ece05e64d406443c3bb2',
    'results/v5.46/manifest.csv': '494bc44737ae8cb3eee77ca813bdd7145ba1ad0721f893f1af7f86ce72c44f4f',
    'results/v5.47/manifest.csv': '4b12de4870e2fd235f71afd2fadc9131c26c9b78abb516a0ff047a30a007e6f9',
    'results/v5.48/manifest.csv': 'e74c84fabed7c821bdb4e3ab3a0cd39e4251c67f5db0793f460a572ba6c99702',
    'results/v5.49/manifest.csv': 'd02423a8af7ee9f0c37281dff2bbe4cdf583ee6561df045d6d194c481ee5e0a8',
    'results/v5.50/screen.csv': '8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a',
    'results/v5.51/manifest.csv': '386d923a01c3027c23f4989aa358ad84910f1097a1a2853f17cb9126929d7a1d',
    'results/v5.51/screen.csv': '3c5928001b94f30662db59ff6d20509aba6ef7746f609637c738c1f9c8967664',
    'results/v5.53/manifest.csv': '9d2d407cb63d06da841edac935dfd8c82cd8014370e0f67dc9c1009fb361a5f2',
    'results/v5.53/screen.csv': 'd3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15',
    'results/v5.54/manifest.csv': 'efe74665db209c53f3698e7a216f6b3ea9e14945cda630565ca405f347d45a12',
    'results/v5.54/screen.csv': '9419440623e2918728eace9b179a74b621414e08381a3beb04100de78b5c48f5',
    'results/v5.55/manifest.csv': 'd6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054',
    'results/v5.56/manifest.csv': '1e56397c04d287456779b201b13b9a9f7cd020ca9efd435eee9168ad4abbcdd4',
    'results/v5.56/screen.csv': 'b47a4f972ade9f6b17d69b635a7c11c8064fca9a925f7000793453a64141b707',
    'results/v5.57/manifest.csv': '93303ef427d3e3c161560a1ae4b84706e0d548e9fcf21bcb76c1251b42dd4891',
    'results/v5.57/screen.csv': '48078f9a45c0b354a516d7b58532ca758b0a194e7baa070878a45192de7c378c',
    'results/v5.58/manifest.csv': '3c7e0c834f1159b5888313cba270e603c863ceea7285bf057005fc4b6a918397',
    'results/v5.58/screen.csv': '0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f',
    'results/v5.59/screen.csv': '1930fb733fca9ca6daec0d6eb0716eb2c268ab9f9054240bdca1806438ad0504',
}


def prior_frame(path, cols):
    p = ROOT / path
    if sha256(p.read_bytes()).hexdigest() != RESERVATION_PINS[path]:
        raise ValueError(f'Changed reservation {path}')
    return pd.read_csv(p, usecols=lambda c: c in cols)


def reservations():
    reserved = set()
    for path in RESERVATION_PINS:
        f = prior_frame(path, ['event', 'all_ids', 'ms_ids', 'ms_id', 'mainshock_aliases'])
        if 'event' not in f:
            continue
        for r in f.to_dict('records'):
            if pd.isna(r['event']):
                continue
            reserved.add(r['event'])
            for k in ('all_ids', 'ms_ids', 'mainshock_aliases'):
                if k in r and pd.notna(r[k]):
                    reserved.update(json.loads(r[k]))
            if 'ms_id' in r and pd.notna(r['ms_id']):
                reserved.add(r['ms_id'])
    return reserved


def discovery(work, first, last, name):
    p = work / name
    if not p.exists():
        b = check_output(['curl', '-fsSL', '--proto', '=https', '--max-time', '60',
                          f'{API}?format=geojson&producttype=oaf&starttime={first}&endtime={last}'])
        p.write_bytes(b)
    doc = json.loads(p.read_bytes())
    rows = doc['features']
    if doc['metadata']['count'] != len(rows) or len(rows) != len({x['id'] for x in rows}):
        raise ValueError('Incomplete discovery')
    return rows


def details(work, reserved):
    # Autumn new-mainshock discovery is separate from older-origin candidates.
    autumn = discovery(work, '2026-10-01', '2026-11-20', 'octnov.json')
    print('Autumn mainshocks, unreserved:', len(autumn),
          sum(not (set((x['properties'].get('ids') or '').strip(',').split(',')) | {x['id']}) & reserved
              for x in autumn))
    eligible = []
    for y in (2025, 2026):
        rows = discovery(work, f'{y}-01-01', f'{y}-12-31', f'{y}.json')
        print('Annual OAF mainshocks:', y, len(rows))
        for x in rows:
            e, t = x['id'], x['properties']['time']
            ids = set((x['properties'].get('ids') or '').strip(',').split(',')) | {e}
            if ids & reserved or t > UPDATE_END - 60*DAY or pd.Timestamp(t, unit='ms').strftime('%Y-%m') == '2025-12':
                continue
            eligible.append((e, t))
    (work/'meta').mkdir(exist_ok=True)

    def one(pair):
        e, t = pair
        try:
            ps = products(e, work/'meta')
            obj = json.loads((work/'meta'/f'{e}.json').read_bytes())
            ids = {e, obj['id']} | set(obj['properties']['ids'].strip(',').split(','))
            if ids & reserved:
                return e, len(ps), 'alias_reserved', []
            out = []
            for p in ps:
                u, i = p.get('updateTime', 0), p.get('indexTime', 0)
                if (p.get('source') != 'us' or p.get('status') != 'UPDATE' or not UPDATE_START <= u < UPDATE_END
                        or u < t+60*DAY or i >= UPDATE_END or i < u):
                    continue
                r = dict(event=e, vid=f'{e}/{u}', source='us', code=p['code'], update_time=str(u), t0='')
                rec = check(r, ps)
                if rec['status'] == 'ok':
                    out.append(rec)
            return e, len(ps), 'ok', out
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return e, 0, type(exc).__name__, []

    log, selected = [], []
    with ThreadPoolExecutor(6) as pool:
        for e, n, status, out in pool.map(one, eligible):
            log.append(dict(event=e, n=n, status=status, n_candidate=len(out)))
            selected.extend(out)
    pd.DataFrame(log).to_csv(work/'screen_detail.csv', index=False)
    print('Eligible origins, authenticated candidate products, sequences:',
          len(eligible), len(selected), len({r['event'] for r in selected}))
    return pd.DataFrame(selected)


def prior_geometry(work):
    # All older archive reservations precede this period, per V5.59.
    for v in PINS:
        d = prior_frame(f'results/v5.{v}/manifest.csv', ['t0', 't1'])
        end = d.t0+7*DAY if v in WEEKS else d.t1
        if end.max() > START:
            raise ValueError(f'Past panel {v} intersects')
    for v in (*SCREEN_PINS, 50):
        d = prior_frame(f'results/v5.{v}/screen.csv', ['t1'])
        if d.t1.max() > START:
            raise ValueError(f'Past screen {v} intersects')
    rows = []
    for v in (24, 42):
        p = prior_frame(f'results/v5.{v}/manifest.csv', ['event', 'code', 'update_time', 't0', 'data_sha256'])
        p = p.dropna(subset=['t0'])
        p = p[(p.t0+7*DAY > START) & (p.t0 < END)]
        for r in p.itertuples():
            rows.append(dict(version=v, event=r.event, code=str(r.code), source='us',
                             update_time=str(int(r.update_time)), t0=int(r.t0), t1=int(r.t0+7*DAY), expected=r.data_sha256))

    def one(r):
        digest, _ = fetch(r, 'forecast_data', work/'prior')
        if digest != r['expected']:
            return dict(**r, valid=False)
        f = json.loads((work/'prior'/r['update_time']/'forecast_data.json').read_bytes())
        g = f['parameters']['aftershock_search_region']
        if 'SphRegionCircle' not in g:
            return dict(**r, valid=False)
        return dict(**r, valid=True, lat=g['center']['lat'], lon=g['center']['lon'], radius=g['radius'])

    with ThreadPoolExecutor(5) as pool:
        out = list(pool.map(one, rows))
    print('Prior window original geometry authenticated:', sum(r['valid'] for r in out), '/', len(out))
    pd.DataFrame(out).to_csv(work/'prior_geo.csv', index=False)
    # Failed geometry reserves the entire temporal interval conservatively.
    prior = [(r['t0'], r['t1'], r.get('lat'), r.get('lon'), r.get('radius')) for r in out]
    for v, file in [(55, 'manifest'), (58, 'screen')]:
        for r in prior_frame(f'results/v5.{v}/{file}.csv',
                             ['t0', 't1', 'reg_lat', 'reg_lon', 'reg_radius']).itertuples():
            prior.append((r.t0, r.t1, r.reg_lat, r.reg_lon, r.reg_radius))
    if END != prior_frame('results/v5.43/manifest.csv', ['t0']).t0.min():
        raise ValueError('Changed sealed boundary')
    return prior


def cells(data, work, candidates, reserved, prior):
    cols = ['vid', 'event', 'model_name', 'has_fd', 'region_filled', 'reg_lat', 'reg_lon', 'reg_radius',
            'cat_end', 'ms_time', 'creation_time', 'update_time', 'region_class', 'min_depth', 'max_depth',
            'all_ids', 'ms_ids', 'ms_id']
    # No archived scores, probabilities or outcomes are read.
    v = pd.read_csv(checked(data, 'versions_qc.csv.gz'), usecols=cols).set_index('vid')
    print('Candidates already in pinned archive:', int(candidates.vid.isin(v.index).sum()), '/', len(candidates))
    etas = set(v[v.model_name.str.startswith('Epidemic', na=False)].event)
    for r in v[v.event.isin(reserved)].itertuples():
        reserved.update(aliases(r))
    rows = []
    for r in candidates.itertuples():
        row = dict(event=r.event, vid=r.vid, update_time=r.update_time, source=r.source,
                   code=r.code, index_time=r.index_time)
        try:
            p = work/'raw'/str(r.update_time)
            f = read_file(p/'forecast.json', r.forecast_sha256)
            fd = read_file(p/'forecast_data.json', r.data_sha256)
            z = v.loc[r.vid]
            i, u = int(r.index_time), int(r.update_time)
            origin, cutoff, c = int(fd['mainshock']['mainshock_time']), int(fd['results']['catalog_end_time']), int(f['creationTime'])
            w, = [w for w in f['forecast'] if w['label'] == '1 Month']
            t0, t1 = w['timeStart'], w['timeEnd']
            g = geom(fd)
            lat, lon, rad, depmin, depmax = g
            cell = (t0, t1, lat, lon, rad)
            obj = json.loads((work/'meta'/f'{r.event}.json').read_bytes())
            ids = ({r.event, obj['id']} | set(obj['properties']['ids'].strip(',').split(','))
                   | set(fd['mainshock']['mainshock_id_list']) | aliases(z))
            row.update(t0=t0, t1=t1, age=(c-origin)/DAY, origin=origin, reg_lat=lat, reg_lon=lon,
                       reg_radius=rad, min_depth=depmin, max_depth=depmax,
                       forecast_sha256=r.forecast_sha256, data_sha256=r.data_sha256,
                       mainshock_aliases=json.dumps(sorted(ids), separators=(',', ':')))
            if ids & reserved:
                reason = 'alias_reserved'
            elif r.event in etas:
                reason = 'etas_excluded'
            elif 111.12*angle(34.5, -118, lat, lon) <= 600+rad:
                reason = 'protected_socal'
            elif not START <= t0 < t1 <= END:
                reason = 'time_cap'
            elif not (z.model_name.startswith('Reasenberg-Jones') and f['model']['name'] == z.model_name
                      and z.has_fd and not z.region_filled and z.region_class == "['SphRegionCircle']"):
                reason = 'model_geometry'
            elif not (origin == z.ms_time and cutoff == z.cat_end and c == z.creation_time and u == z.update_time
                      and origin+60*DAY <= cutoff <= c <= u <= i <= t0-300000 and (c-origin)%DAY == 0):
                reason = 'clock_age'
            elif t1-t0 != 30*DAY or not all(any(b['magnitude'] == m for b in w['bins']) for m in (3, 4)):
                reason = 'horizon_bins'
            elif any(overlap(cell, q) for q in prior):
                reason = 'overlap'
            else:
                np.testing.assert_allclose(g, [z.reg_lat, z.reg_lon, z.reg_radius, z.min_depth, z.max_depth], atol=1e-8, rtol=0)
                read(fd, f, u)
                reason = 'possible'
        except Exception as exc:
            # Failed authentication/validation cannot become eligible.
            reason = 'error_' + type(exc).__name__
        rows.append(dict(**row, status=reason))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    reserve = reservations()
    candidates = details(a.work, reserve)
    if candidates.empty:
        raise ValueError('No metadata candidates to assess; check discovery')
    candidates.to_csv(a.work/'products.csv', index=False)
    if not (a.work/'verified.csv').exists():
        download(a.work/'products.csv', a.work/'raw', a.work/'verified.csv')
    prior = prior_geometry(a.work)
    out = cells(a.data, a.work, pd.read_csv(a.work/'products.csv'), reserve, prior)
    out.to_csv(a.output, index=False, mode='x')
    print(out.groupby('status').size())
    late = out[out.status == 'clock_age']
    if len(late):
        leads = (late.t0-late.index_time)/1000
        print('Clock-age exclusions, lead seconds min/max:', leads.min(), leads.max())


if __name__ == '__main__':
    main()
