"""Fetch named stress-model products and record provenance. Run in stress/."""
import urllib.request as R, urllib.parse as P, json,concurrent.futures as f,sys, pathlib, hashlib, csv, time, os

sources=[
 ('geodynamics/relax','4d74c34d714f39f392013ddef397cd9d13e19093','relax2016',
 ['COPYING','examples/california/mojave/coulomb.sh']+['examples/'+p for p in '''california/mojave/faults/landers_km.flt
california/mojave/faults/hector_km.flt
chile/maule10/faults/lorito+11_km.flt
chile/tocopilla07/faults/bejar-pizzaro+10_km.flt
costarica/faults/yue+13_km.flt
ecuador/faults/muisne-gayes16-prel_km.flt
elmayor/Wei_slipmodel/elmayor_wei_km_complete.flt
haiti/faults/calais+10_km.flt
italy/faults/atzori+09_km.flt
japan/kumamoto16/faults/kumamoto-hayes16-prel_km.flt
japan/kumamoto16/faults/swei16_km.flt
japan/tohoku11/faults/bletery+14_km.flt
japan/tohoku11/faults/wei+11.flt
nepal/faults/wei+15_km_1.flt
nepal/faults/wei+15_km_2.flt
newzealand/canterbury/faults/beavan+10_km.flt
pakistan/balochistan13/faults/avouac+14_km.flt
pakistan/kashmir05/faults/avouac+06.flt
parkfield/faults/dreger+05_km.flt
sichuan/faults/tong+10_km.flt
sumatra/bengkulu07/faults/konca+08_km.flt
sumatra/nias05/faults/konca+07_km.flt
sumatra/wharton12/faults/chlieh+07_km.flt
turkey/van11/faults/elliott+13_km.flt'''.splitlines()]),
 ('cehanagan/StaticStressTriggeringUncertainty','537238e38f08d38dcfd3227194574f6be947863c','hanagan',
 ['README.md']+[f'Relax/{code}/results/{name}_synthetic{i}_FM_stress.txt' for code,name in [('RC','Ridgecrest'),('LA','LAquila'),('UM','UmbriaMarche')] for i in ('','2','3')]),
 ('camcat/crs','e6376f18ce682e508a351c66009cba6ac48faaca','parkfield',
 [f'tutorial/input/fsp/s2004PARKFI01{name}.fsp' for name in ('CUST','DREG','JIxx')]),
 ('seismo-netizen/StressRC','38f8e0ded1a37e43b8678a3b6431783227c8d615','dynamic',
 ['README.md','Stress/RC64_Stress.mat','Stress/RC71_Stress.mat','2010Baja/2010Baja_Stress.mat','Stress/STR_PLT_4ZG.m','2010Baja/STR_PLT_4ZG.m']),
 ('ZhenjiangLiu97/2015-2023-Pamir-earthquakes','5c340a7a14bab37a48a3d1064b8c2d15a1c1a0ad','pamir',
 ['README.md']+[f'{code}_risk.gmt' for code in ['AMFS','KSF','MF','PTS','RE','SKF','SMTS','TTS']]+[n+'_Model.simp' for n in ['20151207_SarezEQ','20160626_MujiEQ','20161125_Sary-TashEQ','20230223_MurghobEQ']]),
 ('Pengchao-He/turkey-earthquake-coulomb-stress','3598c6c5fce81e68a197d51ac5c1afc623c5ae14','turkiye_excluded',
 ['README.md','CITATION.cff','LICENSE','output/f1_f2/CFS_data_f1_f2.txt','output/fault1/CFS_data_fault1.txt','output/fault2/CFS_data_fault2.txt','input/FFM_Turkey_E1.txt','input/FFM_Turkey_E2.txt'])]
def get(url):
 for i in range(3):
  try:
   with R.urlopen(url,timeout=15) as h:return h.read(),h.headers.get('Date')
  except Exception:
   if i==2:raise
   time.sleep(1)
def retrieve(args):
 repo,sha,folder,file=args
 dest=pathlib.Path('raw')/folder/file
 dest.parent.mkdir(parents=True,exist_ok=True)
 url='https://raw.githubusercontent.com/'+repo+'/'+sha+'/'+file
 buf,httpdate=get(url)
 if len(buf)<100:raise ValueError(url)
 dest.write_bytes(buf)
 history=f'https://api.github.com/repos/{repo}/commits?sha={sha}&path={P.quote(file)}&per_page=1'
 try:
  com=json.loads(get(history)[0])[0]
  commitdate=com['commit']['committer']['date']; commiturl=com['html_url']
 except Exception as e:
  print(e);commitdate=commiturl=''
 print(dest,commitdate,flush=True)
 return [str(dest),len(buf),hashlib.sha256(buf).hexdigest(),url,commitdate,commiturl,httpdate]
with f.ThreadPoolExecutor(8) as ex:
 results=list(ex.map(retrieve,[(r,s,d,fi)for r,s,d,files in sources for fi in files]))
if pathlib.Path('SOURCES.csv').exists():
 with open('SOURCES.csv',newline='') as of:
  prior=list(csv.reader(of))[1:]
 assert [(r[0],r[2]) for r in prior]==[(r[0],r[2]) for r in results], 'Archive changed'
 sys.exit(0)
with open('SOURCES.csv','w',newline='') as of:
 cw=csv.writer(of);cw.writerow(['file','bytes','sha256','url','last_file_commit_utc','commit_url','http_date']);cw.writerows(results)
