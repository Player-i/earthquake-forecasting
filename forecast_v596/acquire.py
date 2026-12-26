"""Authenticate fixed, publicly released model/calibration bytes without interpreting any values."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
BASE="https://zenodo.org"
RECORD="11082607"
HEADERS={"User-Agent":"CSEP research metadata audit/1.0","Accept-Encoding":"identity"}
SPECS={
 "nz5yrppe_c.dat":(14792985,"ce4b8f72f6abad42dabdd0564985806a","afdc1ae39bbe2d30179034bd84ebee41da6d6780"),
 "nz5yrsup_c.dat":(14789634,"8d6f4ace4f668b742a122974f87380e9","e3edb690b19c72560eba841a66bce96bcfbf3dec"),
 "GeoNet_catalog2021.txt":(618952,"9b485477df7a38e958c10fcf5048aaf4","7e1ab0dc36dcadca61e4856a0eecc5c874aa1cf9"),
 "nz.testing.nodes.dat":(107831,None,"c4e876b91c083bb14184826c37c0f69af2c31f8a"),
}
NODES="https://raw.githubusercontent.com/bayonato89/reproducibility_global_vs_regional/ebf407b2dacfd14adb1b3717eb9c3f973613d043/data/nz.testing.nodes.dat"

def need(c,msg):
 if not c: raise ValueError(msg)

def external(path):
 p=Path(path)
 need(p.is_absolute() and p==p.resolve(),"absolute external nonsymlink path required")
 need(p!=ROOT and ROOT not in p.parents,"checkout path prohibited")
 need(not any((a/".git").exists() for a in (p,*p.parents)),"Git ancestor prohibited")
 return p

def paths(name):
 need(name in SPECS,"unexpected source name")
 if name=="nz.testing.nodes.dat":return [NODES]
 return [f"{BASE}/records/{RECORD}/files/{name}?download=1",
         f"{BASE}/api/records/{RECORD}/files/{name}/content",
         f"https://raw.githubusercontent.com/KennyGraham1/pyCSEP_followup_paper/a740d3c1c12a9692a0f44fbdb4cb47091053a5ec/data/{name}"]

def verify(name, payload):
 n,md5,blob=SPECS[name]
 need(len(payload)==n,"source byte length mismatch")
 m=hashlib.md5(payload).hexdigest()
 need(md5 is None or m==md5,"published md5 mismatch")
 g=hashlib.sha1(f"blob {n}\0".encode()+payload).hexdigest()
 need(blob is None or g==blob,"pinned Git blob mismatch")
 return {"bytes":n,"md5":m,"sha256":hashlib.sha256(payload).hexdigest(),"git_blob_sha1":g}

def acquire(cache, out):
 cache=external(cache);out=external(out)
 need(not cache.exists() and not out.exists(),"fresh cache and output paths required")
 cache.mkdir(mode=0o700)
 rows=[]; result={"status":"blocked","record":"10.5281/zenodo.11082607","published_utc":"2024-04-29T11:54:16.440598Z",
 "stage":"source_only_hash","rate_values_read":False,"calibration_values_read":False,"target_values_read":False,"assessment_score":None,"records":rows}
 try:
  for name in SPECS:
   done=False
   for u in paths(name):
    row={"file":name,"url":u};rows.append(row)
    try:
     with urllib.request.urlopen(urllib.request.Request(u,headers=HEADERS),timeout=60) as r:
      row.update(http_status=r.status,content_length=r.headers.get("Content-Length"),etag=r.headers.get("ETag"),last_modified=r.headers.get("Last-Modified"),final_url=r.geturl())
      need(r.status==200,"unexpected HTTP status")
      n=SPECS[name][0]
      need(r.headers.get("Content-Length") in (None,str(n)),"source declared length mismatch")
      data=r.read(n+1)
     row.update(verify(name,data))
     with (cache/name).open("xb") as f:f.write(data)
     row.update(status="ok");done=True;break
    except Exception as exc:
     row.update(status="failed",error_type=type(exc).__name__,error=str(exc),http_status=getattr(exc,"code",row.get("http_status")))
   need(done,f"source acquisition failed: {name}")
  result.update(status="acquisition_complete",stage="await_source_ledger_commit")
 except Exception as exc:result.update(error_type=type(exc).__name__,error=str(exc))
 with out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
 return result

if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
 d=acquire(a.cache,a.out);print(d["status"],d["stage"]);raise SystemExit(0 if d["status"]=="acquisition_complete" else 1)
