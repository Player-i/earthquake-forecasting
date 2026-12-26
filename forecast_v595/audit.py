"""Source-only GitHub/DOI provenance, no catalog payloads or scores."""
import argparse, hashlib, json, re, urllib.request, urllib.error
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
GITHUB="https://api.github.com/repos/bayonato89/reproducibility_next_day_california"
COMMIT="6eacae79d0dcf318b29854b79fb4a7dd565a2546"
TREE="3b83a6d88341ccdaa083d0b12ef6b82866cf8fac"
CAT_TREE="c7a0c12e5a753ba6ab2528165e02b33db2ed7fcc"
RAW="https://raw.githubusercontent.com/bayonato89/reproducibility_next_day_california/"+COMMIT+"/"
CODE="code/reproducibility_next_day_california.py"
README="data/catalogues/README"
PRE="preprocessed_inputs/ETAS_DROneDayMd295/README"
DATES="preprocessed_inputs/ETAS_DROneDayMd295/ETAS_DROneDayMd295_dates.csv"
CAT="data/catalogues/catalogue_2007_2018.obj"
CAT_B="data/catalogues/catalogue_2007_2018b.obj"
SPECS={
    CODE:("2877c67722aa66e9fae634635c86e371498f2351",435273,"0434c70008993db8414da41ca23f06e2ff242748da3b80c123d10dd5295adc1e"),
    README:("30d6915ace68212ad011e8cb4facecc61e86257d",104,"a0f66618d3205affb41862eac76500695b155816bdd6455b770628f2ccd35955"),
    CAT:("8666a4960ef3f056bb7e0559ce13e937f0fba6da",3075185,None),
    CAT_B:("2d279e9eb56ff62c9cad9417827bf0b421bc2b44",2917755,None),
    PRE:("1433f43a18ae12b4b44ff0b47462f13c1cf3e75f",224,None),
    DATES:("d67b970abfd516ffb3d6c227d05a0cb6fa4c3291",10576,None)
}
DOI="10.24433/CO.0698383.v1"
DATACITE="https://api.datacite.org/dois/"+DOI
CAPSULE="https://codeocean.com/capsule/3685334/tree/v1"
URLS={GITHUB+"/git/commits/"+COMMIT:262144,GITHUB+"/git/trees/"+TREE+"?recursive=1":2000000,
      GITHUB+"/git/trees/"+CAT_TREE:131072,RAW+CODE:435273,RAW+README:104,DATACITE:2000000}
def need(x,why):
    if not x:raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def blobhash(b):return hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None
def fetch(url,rows,method="GET"):
    need((method=="GET" and url in URLS) or (method=="HEAD" and url==CAPSULE),"unapproved path")
    r={"url":url,"method":method}
    rows.append(r)
    try:
        with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url,method=method,headers={"User-Agent":"CSEP research metadata audit/1.0","Accept-Encoding":"identity"}),timeout=25) as response:
            r["http_status"]=response.status
            need(response.status==200 and response.headers.get("Content-Encoding","identity")=="identity","HTTP response contract")
            cap=0 if method=="HEAD" else URLS[url]
            data=response.read(cap+1)
        need(len(data)<=cap,"response exceeds fixed size limit")
        r.update(status="ok",bytes=len(data),sha256=sha(data))
        return data
    except Exception as e:
        r.update(status="failed",error_type=type(e).__name__,http_status=getattr(e,"code",r.get("http_status")))
        raise
def tree(doc,expected):
    need(doc["sha"]==expected and doc["truncated"] is False,"Git tree identity/truncation")
    rows={r["path"]:r for r in doc["tree"]}
    need(len(rows)==len(doc["tree"]),"duplicate tree path")
    return rows
def validate_metadata(commit,full,sub):
    need(commit["sha"]==COMMIT and commit["tree"]["sha"]==TREE,"commit identity")
    rows=tree(full,TREE); cs=tree(sub,CAT_TREE)
    need(len(rows)==331 and len(cs)==6,"pinned tree inventory size")
    need(rows["data/catalogues"]["sha"]==CAT_TREE and rows["data/catalogues"]["type"]=="tree","catalog subtree mismatch")
    result={}
    for p,(h,n,_) in SPECS.items():
        a=rows[p]
        need(a["sha"]==h and a["size"]==n and a["type"]=="blob","pinned object identity")
        if p.startswith("data/catalogues/"):
            b=cs[p.rsplit("/",1)[1]]
            need(all(b[k]==a[k] for k in ("sha","size","type")),"subtree entry mismatch")
        result[p]={"git_blob_sha1":h,"bytes":n}
    receipt_like=[p for p in rows if re.search(r"(?:receipt|issuance|issued|submission|timestamp|provenance|manifest|version|history|(?:^|/)logs?(?:[./]|$))",p,re.I)]
    return {"commit_time":commit["committer"]["date"],"tree_entries":len(rows),"catalog_subtree_entries":len(cs),"objects":result,"receipt_like_names":receipt_like}
def source_association(s):
    lines=s.splitlines()
    inds=[i for i,l in enumerate(lines) if re.match(r"^\s*filters_ETAS_DROneDayMd295\s*=",l)]
    need(len(inds)==1,"unique named-model filter")
    i=inds[0]
    expected=[
        "start_epoch_ETAS_DROneDayMd295 = csep.utils.time_utils.strptime_to_utc_epoch(str(min(forecast_dates[24])))",
        "end_epoch_ETAS_DROneDayMd295 = csep.utils.time_utils.strptime_to_utc_epoch(str(max(forecast_dates[24])))",
        "filters_ETAS_DROneDayMd295 = [f'origin_time >= {start_epoch_ETAS_DROneDayMd295}', f'origin_time < {end_epoch_ETAS_DROneDayMd295}']",
        "with open ('data/catalogues/catalogue_2007_2018.obj', 'rb') as obj:",
        "catalogue_ETAS_DROneDayMd295 = pickle.load(obj)",
        "catalogue_ETAS_DROneDayMd295 = catalogue_ETAS_DROneDayMd295.filter(filters_ETAS_DROneDayMd295)"]
    need([v.strip() for v in lines[i-2:i+4]]==expected,"named-model source association")
    return i+1

def validate_source(code,readme):
    for p,data in ((CODE,code),(README,readme)):
        h,n,hh=SPECS[p];need(len(data)==n and sha(data)==hh and blobhash(data)==h,"source byte identity")
    i=source_association(code.decode("utf-8"))
    need("prospective Mw 3.95+" in readme.decode(),"catalog README contract")
    return {"source_filter_line_1based":i,"named_artifact":CAT,"code_and_readme_exact":True,
            "coverage_verified":False,"depth_boundary_verified":False,"historical_issue_clock_verified":False}
def run(get=fetch):
    rows=[];out={"status":"blocked","records":rows,"catalog_payloads_read":False,"rate_payloads_read":False,"assessment_score":None,"eligible_for_issuance_score":0}
    try:
        read=lambda url:json.loads(get(url,rows))
        out.update(validate_metadata(read(GITHUB+"/git/commits/"+COMMIT),read(GITHUB+"/git/trees/"+TREE+"?recursive=1"),read(GITHUB+"/git/trees/"+CAT_TREE)))
        out.update(validate_source(get(RAW+CODE,rows),get(RAW+README,rows)))
        out["status"]="github_artifact_identity_verified"
    except Exception as e:out.update(github_error_type=type(e).__name__,github_error=str(e)[:300])
    try:
        attr=json.loads(get(DATACITE,rows))["data"]["attributes"]
        need(attr["doi"].lower()==DOI.lower() and attr["url"]==CAPSULE,"capsule DOI URL mismatch")
        out.update(capsule_doi_verified=True,capsule_version=attr.get("version"),capsule_url=attr["url"])
    except Exception as e:out.update(capsule_doi_verified=False,capsule_metadata_error=type(e).__name__)
    try:get(CAPSULE,rows,method="HEAD");out["capsule_head_accessible"]=True
    except Exception:out["capsule_head_accessible"]=False
    out["capsule_file_identity_verified"]=False
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    need(a.output==a.output.resolve() and ROOT not in a.output.parents and not a.output.exists(),"fresh external output")
    x=run()
    with a.output.open("x") as f:json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
    print(x["status"],x.get("capsule_doi_verified"),x.get("capsule_head_accessible"),x.get("github_error"))
    return 0 if x["status"]=="github_artifact_identity_verified" else 1
if __name__=="__main__":raise SystemExit(main())
