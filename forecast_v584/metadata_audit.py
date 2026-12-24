import argparse, concurrent.futures, urllib.request, hashlib, json, re
from html.parser import HTMLParser
from datetime import datetime, timedelta
from pathlib import Path
class Listing(HTMLParser):
    def __init__(self):
        super().__init__();self.rows={};self.cur=None;self.anchor=None;self.refs={}
    def handle_starttag(self,t,a):
        d=dict(a)
        if t=='tr' and d.get('data-id'):
            self.cur=d['data-id'];self.rows[self.cur]=[]
        if self.cur and d.get('data-tooltip'):
            v=d['data-tooltip']
            if v not in self.rows[self.cur]:self.rows[self.cur].append(v)
        if t=='a' and 'href' in d:self.anchor=d['href'];self.txt=''
    def handle_data(self,d):
        if self.anchor:self.txt+=d
    def handle_endtag(self,t):
        if t=='tr':self.cur=None
        if t=='a' and self.anchor:
            txt=self.txt.strip()
            if re.fullmatch(r'20\d\d-\d\d-\d\d-\d{4}',txt):
                self.refs[txt]=self.anchor
            self.anchor=None

fixed={
'2026-01-05-1800':'1hQc7r2SlEVKYr0p7Ux4waMqDnemWVr8r',
'2026-02-09-1800':'1HEGoBNtYc1kcxsxbXY2CQ2HDtOB-grPh',
'2026-03-09-1800':'1oaB4cb8c1YZ5Mvd6nFkuOs3R3Q92LeTY',
'2026-04-06-1800':'1hUGNNhawsD7MQ5MZPil-a_wKSgiMmuKF',
'2026-05-04-1800':'1vdvC2gH6trVeZD6hHgo9gjYjalmHvXF2',
'2026-06-01-1800':'10edxbejvN_M0Ho_QBCAC-RAYFOh1-ZNT'
}
base='https://drive.google.com/drive/folders/'
sources={
'pre2019':'https://sftp.gns.cri.nz/pub/davidh/NZ-OEF/',
'forecast_listing':'https://drive.google.com/embeddedfolderview?id=1rHy1vAMc5TeLvu9tU5bPYoFK6u3NGJXi#list',
'vintage_listing':base+'16sEVe3E73GjNlr31cwPag5BOhk1RntC-',
**{d:base+i for d,i in fixed.items()}}
def get(k,u):
    out={'source_url':u}
    try:
        with urllib.request.urlopen(u,timeout=16) as r:
            data=r.read(1500001)
            out.update({'http_status':r.status,'listed_bytes':len(data),'sha256_dynamic_listing':hashlib.sha256(data).hexdigest(),'body_truncated':len(data)>1500000})
            assert len(data)<=1500000,'listing exceeds byte bound'
        p=Listing();p.feed(data.decode('utf8','replace'))
        if k=='forecast_listing':
            out.update({'dated_folder_count':len(p.refs),'first':min(p.refs),'last':max(p.refs),'fixed_folder_links':{d:p.refs.get(d) for d in fixed}})
        elif k=='vintage_listing':
            out['listed_item_count']=len(p.rows)
            out['example_first_last']=[next(iter(p.rows.values()))[0],list(p.rows.values())[-1][0]] if p.rows else None
        elif k in fixed:
            items=[]
            for item_id,vals in p.rows.items():
                if not vals:continue
                name=vals[0].split(' ')[0]
                if name not in {'counts2.pdf','loglik2.csv','msg.txt','spatial2.Rda','ssNZ-version.txt','events.Rda','note.txt'}:continue
                mod=next((v for v in vals[1:] if re.match(r'^\d+\s',v)),None)
                size=next((v.split('\n')[0] for v in vals[1:] if v.startswith('Size:')),None)
                items.append({'name':name,'drive_metadata_id':item_id,'displayed_modified':mod,'rounded_size':size})
            out['item_metadata']=items
        return k,out
    except Exception as e:
        out.update({'http_status':getattr(e,'code',None),'error_type':type(e).__name__,'error':str(e)})
        return k,out

def main():
    parser = argparse.ArgumentParser(description='Replay fixed metadata listings without overwriting the version ledger')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    if out == root or root in out.parents or out.exists():
        parser.error('use a new output path outside the research checkout')
    args.out = out
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
        listings=dict(ex.map(lambda kv:get(*kv),sources.items()))
    refs=listings.get('forecast_listing',{}).get('fixed_folder_links',{})
    res={'protocol_commit':'dcb18662afca7bd6ba2ed609fa0ee25a6f999238','status':'metadata_checkpoint_assessment_blocked',
         'pre_freeze_reconnaissance':{'source_site_and_technical_description_read':True,'folder_metadata_viewed':True,'forecast_or_target_item_bytes_fetched':False,'pre2019_link_status':404,'all_six_2026_folders_status':200,'embedded_folder_count':199,'source_nominal_cutoff_utc':'18:00','source_approximate_publication_utc':'20:25','march9_forecast_displayed_modified':'31 mar','public_technical_notes_contain_qualitative_historical_model_assessment':True},
         'post_freeze_listing_metadata_only':listings,
         'fixed_folder_identity_match':all(refs.get(d)==base+i for d,i in fixed.items()) if refs else None,
         'eligible_assessment_windows':0,
         'blockers':['No exact immutable historical receipt or publication clocks; archive modification dates display calendar days only and can be after forecast start.','Nominal public release about 20:25 UTC follows nominal 18:00 UTC target start; no as-issued post-release simulation timestamps established.','March 9 nominal forecast file listings show March 31 modification, so as-issued identity not assured.','Exact depth and assessment catalog/version cannot be established without later separately locked source-only item audit.','No eligible assessment yet, so complete overlap exclusion not asserted.'],
         'forecast_or_target_item_payloads_fetched':False,'scores_computed':False}
    res['assessment_score'] = None
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n')
    print('metadata statuses', {k:v.get('http_status') for k,v in listings.items()})
    print('fixed identity match',res['fixed_folder_identity_match'])

if __name__ == '__main__':
    main()
