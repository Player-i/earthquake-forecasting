"""Rebuild the physical inputs from pinned source files, checking each SHA-256."""
from pathlib import Path
import subprocess,sys,csv,shutil,urllib.request,hashlib
from concurrent.futures import ThreadPoolExecutor
from .fields import HERE,FILES
from .common import check,sha

def download(task):
    dst,url,expected=task
    if not dst.exists():
        check(url.startswith('https://raw.githubusercontent.com/'),'Unexpected host')
        dst.parent.mkdir(exist_ok=True,parents=True)
        with urllib.request.urlopen(url,timeout=90) as req:
            b=req.read()
        check(hashlib.sha256(b).hexdigest()==expected,'Download mismatch '+url)
        with dst.open('xb') as fd: fd.write(b)
    check(sha(dst)==expected,'Changed local source '+str(dst))

def acquire(out):
    out=out.resolve()
    jobs=[]
    for sub in ['fault','gps','gps/daily','stress']:
        src=HERE/'sources'/sub
        dst=out/sub
        dst.mkdir(parents=True,exist_ok=True)
        if sub=='stress':
            shutil.copyfile(src/'SOURCES.csv',dst/'SOURCES.csv')
            with (src/'SOURCES.csv').open() as fp:
                for r in csv.DictReader(fp): jobs.append((dst/r['file'],r['url'],r['sha256']))
            continue
        hashes={row.split()[1]:row.split()[0] for row in (src/'SHA256SUMS').read_text().splitlines()}
        if sub=='fault':
            urls=[(src/'sources.tsv').read_text().splitlines()[0].split()[1]]
        else:
            urls=[r.split()[-1] for r in (src/'SOURCES.txt').read_text().splitlines()
                  if r.startswith(('Raw file ','https://raw.')) and 'GPS_OK.gmt' not in r]
        for url in urls:
            name=url.split('/')[-1]
            if sub=='fault': name='lizstarin_all_events.ndk'
            jobs.append((dst/name,url,hashes[name]))
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(download,jobs))
    for sub,name in [('fault','prepare_legacy.py'),('gps','convert_itrf.py'),('gps/daily','convert_daily.py'),('stress','index.py')]:
        src=HERE/'sources'/sub
        dst=out/sub
        if sub=='fault': shutil.copy(src/'prepare.py',dst)
        shutil.copy(src/name,dst)
        subprocess.run([sys.executable,name],cwd=dst,check=True)
    table={s.split()[1]:s.split()[0] for s in (HERE/'sources.sha256').read_text().splitlines()}
    for f in FILES: check(sha(out/f)==table[f],'Derived mismatch '+f)
    print('Physical inputs verified')

if __name__=='__main__': acquire(Path(sys.argv[1]))
