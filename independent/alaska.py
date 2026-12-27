"""One-case frozen retrospective check. Verification inputs never enter development."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import argparse
import csv
import json
import math
from pathlib import Path
import tarfile
from urllib.parse import urlsplit, parse_qs
import zipfile
from chron import archive, refresh
from m4binary import refresh as old
from oaf import panel
from .bind import AK, OUT, PLAN, require, dumps, store

LOCK = 'b6896bd77f38f496941375d0637c8cc8f710a12deefb31c729c1b4176bc97a8e'
PRIMARY = 'd744919a457ec7ea42065c7932264efe30d50a2ed23429d361a54169b34583dd'
CHECK = '3128b9e43e2d46a58db0f6818df388da6d084d76f0b63dc8e3f40e4cca370576'
URL = ('https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2026-10-01'
       '&endtime=2026-11-01&minmagnitude=2.5&orderby=time-asc&limit=20000')


def read(path, pin):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == pin, f'Changed input {path}')
    return b


def ms(t):
    dt = datetime.fromisoformat(t)
    require(dt.tzinfo == timezone.utc, 'UTC required')
    return round(dt.timestamp()*1000)


def hit(r, entry):
    t, lat, lon, depth, m, ids = entry
    return (r['start'] <= t < r['end'] and m >= 3.95 and set(r['aliases']).isdisjoint(ids)
            and r['min_depth'] <= depth <= r['max_depth']
            and 111.12*panel.angle(lat, lon, r['reg_lat'], r['reg_lon']) <= r['radius'])


def verify(r, entries, generated, start, end):
    require(start <= r['start'] and r['end'] <= end and
            r['end'] + 4*panel.WEEK <= generated <= datetime.now(timezone.utc).timestamp()*1000,
            'Immature or incomplete coverage')
    seen = set()
    selected = []
    for key, t, lat, lon, depth, mag, ids, kind in entries:
        require(key and key not in seen and key in ids and start <= t <= end and
                -90 <= lat <= 90 and -180 <= lon <= 180 and math.isfinite(depth)
                and 2.5 <= mag < 11, 'Invalid catalog record or duplicate ID')
        seen.add(key)
        if kind == 'earthquake' and hit(r, (t,lat,lon,depth,mag,ids)):
            selected.append(key)
    require(AK in seen, 'Missing mainshock')
    return sorted(selected)


def primary(r, src):
    obj = json.loads(read(src/'october.json', PRIMARY))
    m = obj['metadata']
    rows = obj['features']
    require(obj['type']=='FeatureCollection' and m['status']==200 and m['url']==URL
            and m['offset']==1 and 0<len(rows)<m['limit']==20000
            and m.get('count',len(rows))==len(rows), 'Unexpected USGS monthly response')
    def events():
        last = 0
        for f in rows:
            p = f['properties']
            require(f['type']=='Feature' and f['geometry']['type']=='Point' and
                    last <= p['time'] <= p['updated'] <= m['generated'], 'Invalid feature clock')
            last = p['time']
            lon, lat, depth = f['geometry']['coordinates']
            yield f['id'], last, lat, lon, depth, p['mag'], p['ids'].strip(',').split(','), p['type']
    hits = verify(r, events(), m['generated'], ms('2026-10-01T00:00:00Z'), ms('2026-11-01T00:00:00Z'))
    return dict(sha256=PRIMARY, generated=old.utc(m['generated']), source_url=URL,
                rows=len(rows), m4_events=hits, y=int(bool(hits)))


def secondary(r, src):
    b = read(src/'astro.zip',CHECK)
    with zipfile.ZipFile(BytesIO(b)) as z:
        raw = z.read('artifact.tar')
    with tarfile.open(fileobj=BytesIO(raw)) as tf:
        def get(name):
            return json.load(tf.extractfile('./'+name))
        d = get('analysis/catalog.json')
        m = get('methodology/metadata.json')
        checks = m['checks']
        require(d['source']=='USGS ComCat' and m['scope']==[d['coverage_start'],d['coverage_end']]
                and len(d['rows'])==m['total']==m['reconciliation']['matched']
                and checks['analysisParity'] and checks['integrity']==['ok']
                and checks['archiveIssues']==checks['duplicateIds']==0, 'Catalog checks failed')
        # Verify source partitions covering this week, using only receipt metadata.
        times = {}
        def events():
            for row in d['rows']:
                p = dict(zip(d['columns'],row,strict=True))
                key, t = p['id'], ms(p['timestamp'])
                ids = {key}
                if r['start'] <= t < r['end']:
                    e = get('event/data/'+key.encode().hex()+'.json')
                    a = e['event']
                    require(a['event_id']==key and a['event_type']=='earthquake'
                            and ms(a['origin_time'])==t and a['csv_match_state']=='matched',
                            'Different event record')
                    ids.update(e['aliases'])
                    url = urlsplit(a['geojson_url'])
                    q = parse_qs(url.query, strict_parsing=True)
                    lo, hi = (ms(q[k][0]+'Z') for k in ('starttime','endtime'))
                    require(url._replace(query='').geturl()==old.SERVICE and
                            set(q)=={'format','starttime','endtime','minmagnitude','eventtype','orderby'}
                            and q['minmagnitude']==['2.5'] and q['eventtype']==['earthquake'] and
                            q['format']==['geojson'] and lo<=t<=hi and
                            r['end']+4*panel.WEEK<=ms(a['observed_at'])<=ms(m['measuredAt']),
                            'Unverified or immature source segment')
                    times[lo,hi] = a['geojson_sha256']
                yield key,t,p['latitude'],p['longitude'],p['depth_km'],p['magnitude'],ids,'earthquake'
        hits = verify(r,events(),ms(m['reconciled']),ms(d['coverage_start']),ms(d['coverage_end']))
        reached = r['start']
        parts = []
        for (lo,hi),h in sorted(times.items()):
            require(lo<=reached and hi>lo,'Catalog gap')
            reached = max(reached,hi)
            parts.append(dict(start=old.utc(lo),end=old.utc(hi),source_digest=h))
        require(reached>=r['end'],'Short coverage')
        return dict(sha256=CHECK, reconciled=m['reconciled'], rows=m['total'],
                    partitions=parts, m4_events=hits,y=int(bool(hits)))


def compare(r,y,p):
    def log(v):
        v = min(1-1e-6,max(1e-6,v))
        return math.log(v) if y else math.log1p(-v)
    return [dict(model=k,y4=y,p4=v,observed_probability=v if y else 1-v,
                 gain=math.exp(log(v)-log(p)), brier=(v-y)**2, ceiling=math.exp(-log(p)))
            for k,v in dict(USGS=p, **r['models']).items()]


def run(src, data):
    r = json.loads(read(OUT/'frozen.json',LOCK))
    read(PLAN,r['plan_sha256'])
    pair, _ = refresh.frozen()
    issue = pair[0]
    require(r['vid']==issue.vid and set(r['aliases'])==old.version_aliases(data,pair)[0],
            'Changed release or aliases')
    product = json.loads(read(OUT/'source/1792235834421.json', issue.forecast_sha256))
    a,b = primary(r,src), secondary(r,src)
    info = dict(forecast_lock=LOCK, issued_product=issue.forecast_sha256,
                primary=a, crosscheck=b, agreed=a['m4_events']==b['m4_events'])
    store(OUT/'verification.json',dumps(info))
    require(info['agreed'], 'Verification sources differ, inspect verification.json')
    p = archive.reference(product, issue)
    require(p==old.reference(data,[issue])[0,1], 'Different original USGS bin')
    rows=compare(r,a['y'],p)
    import io
    f = io.StringIO()
    wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    store(OUT/'alaska.csv', f.getvalue().encode())
    print(f.getvalue())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('data',type=Path)
    args=parser.parse_args()
    run(args.source,args.data)
