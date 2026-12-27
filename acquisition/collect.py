"""Verify the archive offline. Optional downloads require access to USGS ComCat."""
import argparse, base64, csv, hashlib, json, re, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
API='https://earthquake.usgs.gov/fdsnws/event/1/query'
PRODUCT='https://earthquake.usgs.gov/product/oaf/'
PAIR=('forecast.json','forecast_data.json')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def get(url):
    require(url.startswith((API+'?',PRODUCT)),'Invalid origin')
    time.sleep(.35)
    with urlopen(Request(url,headers={'User-Agent':'OAF-research-capture/1.0'}),timeout=40) as response:
        require(response.status==200 and response.geturl()==url,'Unexpected HTTP response')
        return response.read()


def identifier(s):
    require(isinstance(s,str) and re.fullmatch('[a-zA-Z0-9_-]+',s),'Unsafe identifier')
    return s


def sha(b):
    return hashlib.sha256(b).hexdigest()


def product(target,code,update,name,h,fetch):
    require(name in PAIR and re.fullmatch('[0-9]{13}',str(update)) and re.fullmatch('[0-9a-f]{64}',h),'Bad product')
    url=PRODUCT+identifier(code)+'/us/'+str(update)+'/'+name
    if target.exists():
        raw=target.read_bytes()
    elif fetch:
        raw=get(url)
    else:
        return None
    require(sha(raw)==h,'Digest mismatch '+str(target))
    doc=json.loads(raw)
    require(('forecast' if name==PAIR[0] else 'mainshock') in doc,'Missing product fields')
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:
            f.write(raw)
    return doc


def historical(fetch=False,root=HERE):
    with (root/'historical.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==len({r['event'] for r in rows})==len({r['update_time'] for r in rows})==47,'Incomplete historical list')
    counts=[0,0]
    for r in rows:
        t=int(r['update_time'])
        start,end=int(r['t0']),int(r['t1'])
        require(t<=int(r['index_time'])<start and end-start==604800000,'Bad clock')
        for k,(name,key) in enumerate(zip(PAIR,['forecast_sha256','data_sha256'])):
            path=root/'cache'/str(t)/name
            z=product(path,r['code'],t,name,r[key],fetch)
            if z is None:
                require(k or not int(r['bundled']),'Bundled file missing')
                continue
            if k==0:
                week,=[w for w in z['forecast'] if w['timeStart']==start and w['timeEnd']==end]
                m4,=[b['probability'] for b in week['bins'] if b['magnitude']==4]
                obs={b['magnitude']:b['count'] for b in z['observations']}
                require(z['creationTime']==int(r['creation']) and m4==float(r['published_m4'])
                        and all(obs[j]==int(r['n'+str(j)]) for j in range(3,8)),'Release mismatch')
            counts[k]+=1
    print('47 issued weeks | verified forecast files',counts[0],'| verified technical files',counts[1])
    return counts


def capture(event,folder):
    """Archive a time-stamped event snapshot, including superseded US updates and deletion notices."""
    event=identifier(event)
    raw=get(API+'?'+urlencode(dict(format='geojson',eventid=event,includesuperseded='true')))
    doc=json.loads(raw)
    props=doc['properties']
    require(event in props['ids'].strip(',').split(','),'Wrong event')
    root=folder/event
    root.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    with (root/(now+'-'+sha(raw)+'.geojson')).open('xb') as out:
        out.write(raw)
    total=0
    errors=[]
    for p in props.get('products',{}).get('oaf',[]):
        if (p.get('source'),p.get('type'),p.get('status'))!=('us','oaf','UPDATE'):
            continue
        t,code=p['updateTime'],identifier(p['code'])
        require(type(t) is int and type(p['indexTime']) is int,'Missing release clocks')
        for name in PAIR:
            item=p['contents'].get(name,{})
            if not item.get('sha256') or item.get('url')!=f'{PRODUCT}{code}/us/{t}/{name}':
                errors.append((t,name,'missing, inline or nonstandard product'))
                continue
            h=base64.b64decode(item['sha256'],validate=True).hex()
            product(root/code/str(t)/name,code,t,name,h,True)
            total+=1
    print(event,'verified files',total,'unresolved',len(errors))
    if errors:
        with (root/(now+'-unresolved.json')).open('x') as out:
            json.dump(errors,out)
    return total,errors


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='cmd',required=True)
    verify=subs.add_parser('historical')
    verify.add_argument('--fetch',action='store_true')
    live=subs.add_parser('capture')
    live.add_argument('event')
    live.add_argument('directory',type=Path)
    a=parser.parse_args()
    if a.cmd=='historical':
        n=historical(a.fetch)
        if a.fetch and n!=[47,47]:
            raise SystemExit('Incomplete archive')
    else:
        n,errors=capture(a.event,a.directory)
        if not n or errors:
            raise SystemExit('Incomplete capture. Check event metadata before any use.')
