"""Fixed HEAD-only public EFEHR endpoint availability audit. No payload reading."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
from urllib.request import build_opener, Request, HTTPRedirectHandler
from urllib.error import HTTPError
from forecast_v596.acquire import external, need

URLS=("https://oef.efehr.org/","https://oef.efehr.org/docs","https://oef.efehr.org/openapi.json","https://oef.efehr.org/api/openapi.json")

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def probe(opener=None):
    opener=opener or build_opener(NoRedirect())
    rows=[]
    for url in URLS:
        row={"url":url,"method":"HEAD"}
        try:
            with opener.open(Request(url,method="HEAD",headers={"User-Agent":"Research availability metadata/1.0"}),timeout=12) as r:
                row["http_status"]=r.status
        except HTTPError as e:
            row["http_status"]=e.code;e.close()
        except Exception as e:
            row.update(http_status=None,error_type=type(e).__name__)
        rows.append(row)
    return {"status":"blocked","stage":"operator_archive_metadata_only","timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "forecast_values_read":False,"target_values_read":False,"assessment_score":None,
            "historical_original_issuance_verified":False,"authenticated_original_inputs_verified":False,
            "records":rows,"blocker":"No historical original issuance receipt or immutable input/output provenance established by HEAD availability and public code metadata alone."}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    out=external(a.out);need(not out.exists(),"fresh output required")
    r=probe()
    with out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    print(r["status"],[(x["url"],x["http_status"]) for x in r["records"]])
    return 1
if __name__=="__main__":raise SystemExit(main())
