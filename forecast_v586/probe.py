"""Read-only metadata index and folder list probe; no item bodies or archive replay."""
import argparse, concurrent.futures, datetime as dt, hashlib, json, re
import urllib.error, urllib.parse, urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/v5.84/audit.json"
PIN = "ca0c16eeb45d1dd010fc8293bb392bfa5e519c8a5fa3b1dfd80f3c8f5eeb9081"
CDX = "https://web.archive.org/cdx/search/cdx"
BASE = "https://drive.google.com/drive/folders/"
FIELDS = ["timestamp", "original", "statuscode", "mimetype", "digest", "length"]
ITEM_NAMES = {"counts2.pdf", "loglik2.csv", "spatial2.Rda", "msg.txt", "ssNZ-version.txt"}
EXPLICIT = re.compile(r"^(data-)?(created(-?time|-?date)?|modified(-?time|-?date)?|published(-?time|-?date)?|publication(-?time|-?date)?|revision(-?id)?|datetime)$", re.I)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def fetch(url, cap):
    try:
        with urllib.request.build_opener(NoRedirect()).open(url, timeout=12) as r:
            body = r.read(cap + 1)
            return {"http_status": r.status, "body_bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest()}, body if len(body) <= cap else None
    except Exception as e:
        return {"http_status": getattr(e, "code", None), "error_type": type(e).__name__,
                "error": str(e)}, None

def load_windows():
    data = AUDIT.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("prior audit not identical to frozen source")
    listing=json.loads(data)["post_freeze_listing_metadata_only"]
    result={}
    for k,v in sorted(listing.items()):
        if not re.fullmatch(r"2026-0[1-6]-\d\d-1800", k): continue
        day=dt.date.fromisoformat(k[:10])
        end=day+dt.timedelta(days=28)
        selected={x["name"]: x["drive_metadata_id"] for x in v["item_metadata"] if x["name"] in ITEM_NAMES}
        if set(selected)!=ITEM_NAMES or len(set(selected.values()))!=len(ITEM_NAMES):
            raise ValueError(f"unexpected V5.84 item identity: {k}")
        if not v["source_url"].startswith(BASE): raise ValueError("unexpected folder URL")
        result[k]={"folder":v["source_url"],"day":day,"end":end,"items":selected}
    if len(result)!=6:
        raise ValueError("frozen sample mismatch")
    return result

def cdx_url(url, day, end):
    return CDX+"?"+urllib.parse.urlencode({"url":url, "matchType":"exact",
        "from":day.strftime("%Y%m%d"), "to":end.strftime("%Y%m%d"), "output":"json",
        "fl":",".join(FIELDS), "limit":"500"})

def parse_index(data, url, day, end, name):
    rows=json.loads(data)
    if rows==[]: return []
    if not isinstance(rows,list) or rows[0]!=FIELDS or len(rows)>501:
        raise ValueError("unexpected CDX field contract or row count")
    out=[]
    for row in rows[1:]:
        if len(row)!=len(FIELDS) or not all(isinstance(x,str) for x in row):
            raise ValueError("malformed CDX row")
        item=dict(zip(FIELDS,row))
        instant=dt.datetime.strptime(item["timestamp"],"%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
        if not day<=instant.date()<=end: raise ValueError("capture outside request")
        # Detect exact original or conventional scheme variant; never infer from redirects.
        u=urllib.parse.urlsplit(url); o=urllib.parse.urlsplit(item["original"])
        exact=(u.netloc,u.path,u.query)==(o.netloc,o.path,o.query)
        nonhtml = item["mimetype"] in {"application/octet-stream","application/pdf","text/plain","text/csv","application/x-r-data","application/zip"}
        digest=bool(re.fullmatch(r"[A-Za-z2-7]{32}",item["digest"]))
        within=dt.datetime.combine(day,dt.time(18),dt.timezone.utc)<=instant<dt.datetime.combine(end,dt.time(18),dt.timezone.utc)
        valid_len=item["length"].isdigit() and int(item["length"])>0
        item["candidate_payload_receipt_lead"]=bool(name!="folder" and exact and nonhtml and digest and within and valid_len and item["statuscode"]=="200")
        out.append(item)
    return out

def query(args):
    k,name,url,day,end=args
    q=cdx_url(url,day,end)
    meta,body=fetch(q,1024*1024)
    out={"window":k,"artifact":name,"source_url":url,"index_url":q,**meta}
    try:
        if body is None: raise ValueError("index body unavailable or exceeds cap")
        out["captures"]=parse_index(body,url,day,end,name)
        out["query_valid"]=True
    except Exception as e:
        out.update(query_valid=False, parse_error=f"{type(e).__name__}: {e}")
    return out

class Rows(HTMLParser):
    def __init__(self, ids):
        super().__init__(); self.ids=set(ids);self.active=None;self.rows={}
    def handle_starttag(self, tag, attrs):
        d=dict(attrs)
        if tag=="tr":
            self.active=d.get("data-id") if d.get("data-id") in self.ids else None
            if self.active: self.rows[self.active]=[]
        if self.active:
            for key,value in attrs:
                if value and EXPLICIT.fullmatch(key):
                    self.rows[self.active].append({"attribute":key,"value":value[:128]})
    def handle_endtag(self,tag):
        if tag=="tr": self.active=None

def folder_probe(args):
    k,w=args
    meta,body=fetch(w["folder"],2*1024*1024)
    out={"window":k,"url":w["folder"],**meta}
    if body is not None:
        try:
            p=Rows(w["items"].values());p.feed(body.decode("utf8","replace"))
            out["fixed_ids_present"]={name: ident in p.rows for name,ident in w["items"].items()}
            out["explicit_named_clock_attrs"]={name:p.rows.get(ident,[]) for name,ident in w["items"].items()}
        except Exception as e:
            out["parse_error"]=f"{type(e).__name__}: {e}"
    return out

def parallel(fn,args):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fn,args))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); output=a.out.resolve()
    if output.exists() or output==ROOT or ROOT in output.parents:
        p.error("fresh path outside checkout required")
    windows=load_windows()
    req=[(k,"folder",w["folder"],w["day"],w["end"]) for k,w in windows.items()]
    folder_index=parallel(query,req)
    folder_pages=parallel(folder_probe,windows.items())
    item_index=[]
    if any(r["query_valid"] for r in folder_index):
        for k,w in windows.items():
            for name,ident in sorted(w["items"].items()):
                for url in (f"https://drive.google.com/file/d/{ident}/view",
                            "https://drive.google.com/uc?"+urllib.parse.urlencode({"export":"download","id":ident})):
                    item_index.append((k,name,url,w["day"],w["end"]))
        item_index=parallel(query,item_index)
    report={"source_audit_sha256":PIN,"folder_index_queries":folder_index,
            "folder_page_queries":folder_pages,"item_index_queries":item_index,
            "item_index_gate_closed":not any(r["query_valid"] for r in folder_index),
            "valid_archive_queries":sum(x["query_valid"] for x in folder_index+item_index),
            "possible_payload_receipt_leads":sum(c["candidate_payload_receipt_lead"] for r in item_index for c in r.get("captures",[])),
            "assessment_eligible_windows":0,"forecast_or_target_payloads_fetched":False,"assessment_score":None,
            "status":"metadata_only_no_scoring_authorization"}
    output.write_text(json.dumps(report,indent=2)+"\n")
    print({k:report[k] for k in ("valid_archive_queries","possible_payload_receipt_leads","assessment_eligible_windows")})

if __name__=="__main__":
    main()
