"""Hash-only, fixed mature GeoNet target collection; no scoring here."""
import argparse,hashlib,json,urllib.parse,urllib.request,urllib.error
from pathlib import Path
from forecast_v596.acquire import external,need

START="2026-07-01T00:00:00";END="2026-11-01T00:00:00"
WFS="https://wfs.geonet.org.nz/geonet/ows?"+urllib.parse.urlencode({
    "service":"WFS","version":"1.0.0","request":"GetFeature","typeName":"geonet:quake_search_v1",
    "outputFormat":"csv","maxFeatures":"20000",
    "cql_filter":f"origintime>='{START}.000Z' AND origintime<'{END}.000Z' AND magnitude>=4.9 AND eventtype='earthquake'"})
FDSN="https://service.geonet.org.nz/fdsnws/event/1/query?"+urllib.parse.urlencode({
    "starttime":START,"endtime":END,"minmagnitude":"4.9","eventtype":"earthquake","format":"xml"})
SOURCES={"targets.csv":WFS,"targets.xml":FDSN}
CAP=32*1024*1024
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cache,source_ledger,forecast_ledger,out):
    cache=external(cache);out=external(out)
    need(cache.is_dir() and not out.exists(),"source cache and fresh external output required")
    f=json.loads(forecast_ledger.read_bytes())
    need(f.get("status")=="forecast_gate_passed" and f.get("source_ledger_sha256")==sha(source_ledger)
         and f.get("target_values_read") is False,"forecast gate not complete")
    rows=[];report={"status":"blocked","stage":"target_hash_only","forecast_ledger_sha256":sha(forecast_ledger),
             "source_ledger_sha256":sha(source_ledger),"target_values_parsed":False,"assessment_score":None,"records":rows}
    try:
        for name,url in SOURCES.items():
            row={"file":name,"url":url};rows.append(row)
            try:
                with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url,headers={"User-Agent":"NZ CSEP archive research/1.0","Accept-Encoding":"identity"}),timeout=60) as r:
                    row["http_status"]=r.status
                    need(r.status==200 and r.headers.get("Content-Encoding","identity")=="identity","target response contract")
                    b=r.read(CAP+1)
                need(0<len(b)<=CAP,"target body size")
                with (cache/name).open("xb") as d:d.write(b)
                row.update(status="ok",bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
            except Exception as e:
                row.update(status="failed",error_type=type(e).__name__,error=str(e)[:300],http_status=getattr(e,"code",row.get("http_status")))
                raise
        report.update(status="acquisition_complete",stage="await_target_ledger_commit")
    except Exception as e:report.update(error_type=type(e).__name__,error=str(e)[:300])
    with out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cache","source_ledger","forecast_ledger","out"):p.add_argument(n,type=Path)
    a=p.parse_args();x=run(a.cache,a.source_ledger,a.forecast_ledger,a.out)
    print(x["status"],x.get("error"));raise SystemExit(0 if x["status"]=="acquisition_complete" else 1)
