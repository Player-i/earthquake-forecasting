from urllib import request,error
import csv, json, concurrent.futures as cf, hashlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
leads=list(csv.DictReader(open('/workspace/earthquake-forecasting/acquisition/unverified_leads.csv')))
urls={
 'comcat':'https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&producttype=oaf&starttime=2026-11-20&endtime=2026-12-21',
 'fcfeed':'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/significant_month.geojson',
 'data_cite':'https://api.datacite.org/dois?query=aftershock%20forecasts%20USGS&page%5Bsize%5D=100',
 'sciencebase':'https://www.sciencebase.gov/catalog/items?q=USGS%20aftershock%20forecasts&format=json',
 'zenodo':'https://zenodo.org/api/records?q=USGS%20aftershock%20forecasts',
 'usgs_data':'https://data.usgs.gov/datacatalog/',
 'usgs_oaf':'https://earthquake.usgs.gov/data/oaf/',
 'iris':'https://service.iris.edu/fdsnws/event/1/',
 'crossref':'https://api.crossref.org/works?query=USGS%20aftershock%20forecasts&rows=50',
}
for l in leads:
 for k in ('forecast_url','history_url','metadata_url'):
  urls[f"{l['event']}_{k}"]=l[k]
def check(t):
 key,u=t
 d={'key':key,'url':u,'utc':datetime.now(timezone.utc).isoformat()}
 try:
  with request.urlopen(request.Request(u,headers={'User-Agent':'OAF-research-capture/1.0'}),timeout=12) as r:
   d.update(status=r.status,url_final=r.url,content_type=r.headers.get('Content-Type'))
   if r.status!=200:
    d.update(reason=r.read(140).decode(errors='replace'))
   elif key not in ('fcfeed','comcat') and '_url' not in key:
    z=r.read()
    d.update(size=len(z),sha256=hashlib.sha256(z).hexdigest())
    Path(key+'.response').write_bytes(z)
   elif '_url' in key and not key.endswith('metadata_url'):
    z=r.read()
    d.update(size=len(z),sha256=hashlib.sha256(z).hexdigest())
 except error.HTTPError as e:
  d.update(status=e.code,reason=e.read(120).decode(errors='replace'))
 except Exception as e:
  d.update(err=str(e))
 print(key, d.get('status','error'), d.get('reason',''),d.get('size',''), flush=True)
 return d
def report(urls,file):
 with cf.ThreadPoolExecutor(5) as pool:
  results=list(pool.map(check,urls.items()))
 Path(file).write_text(json.dumps(results,indent=2))
if __name__=='__main__':
 report(urls,'direct.json')
