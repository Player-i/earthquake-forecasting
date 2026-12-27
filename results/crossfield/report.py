"""Generate the two-page PDF with ReportLab 4.4 and Liberation fonts."""
from pathlib import Path
import csv, math, os
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

base=Path(__file__).resolve().parent
def read(name):
    with (base/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))
for code,file in [('R','Sans-Regular'),('B','Sans-Bold'),('S','Serif-Bold'),('M','Mono-Regular')]:
    pdfmetrics.registerFont(TTFont(code,'/usr/share/fonts/truetype/liberation/Liberation'+file+'.ttf'))
W,H=612,792
ink='#112E41'; teal='#006B65'; gray='#476070'; hair='#CAD7DB'; ember='#A54323'; pale='#E9F4F1'; light='#F1F5F6'
os.environ['SOURCE_DATE_EPOCH']='1797897600'
pdf=canvas.Canvas(str(base/'M4-crossfield-review.pdf'),pagesize=(W,H),invariant=1)
pdf.setTitle('Forecasting M4+ aftershocks | Cross-domain calibration')
pdf.setAuthor('Earthquake forecasting research | Internal analysis')
def txt(x,y,msg,f='R',s=11,c=ink,right=False):
    pdf.setFillColor(HexColor(c));pdf.setFont(f,s)
    width=pdfmetrics.stringWidth(msg,f,s)
    if right: x-=width
    assert 0<=x and x+width<=W,(x,y,msg)
    pdf.drawString(x,H-y,msg)
def line(x,y,X,Y,c=hair,w=.7):
    pdf.setLineWidth(w);pdf.setStrokeColor(HexColor(c));pdf.line(x,H-y,X,H-Y)
def dot(x,y,r,c):
    pdf.setFillColor(HexColor(c));pdf.circle(x,H-y,r,fill=1,stroke=0)
def rect(x,y,w,h,c):
    pdf.setFillColor(HexColor(c));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
def wrap(x,y,s,w=522,font='R',size=11.4,leading=15.6,color=ink):
    for t in simpleSplit(s,font,size,w):
        txt(x,y,t,font,size,color);y+=leading
    return y
def header(num,section):
    rect(0,0,612,6,teal)
    txt(44,34,'SEISMOLOGY     /     AFTERSHOCK FORECASTING','B',9,teal)
    txt(568,34,section.upper(),'B',9,gray,True)
    line(44,46,568,46)
    line(44,746,568,746)
    txt(44,765,'RESEARCH BRIEF     /     22 DEC 2026     /     RETROSPECTIVE ANALYSIS','B',8.2,gray)
    txt(568,765,f'{num}    /    2','B',9,teal,True)
def title(s):txt(44,88,s,'S',27)
def sub(y,s):txt(44,y,s,'B',14,teal)
def table(y,rows,edges,highlight=(),h=25):
    for i,row in enumerate(rows):
        top=y+i*h
        if i==0 or i in highlight:rect(44,top,524,h,light if i==0 else pale)
        for j,(msg,x) in enumerate(zip(row,edges)):
            txt(x,top+h*.66,msg,'B' if i==0 or i in highlight else 'R',9.2 if not i else 10.4,teal if i in highlight else ink,j>0)
        line(44,top+h,568,top+h)
def link(y,label,url):
    txt(44,y,label,'B',10,teal)
    pdf.linkURL(url,(43,H-y-3,44+pdfmetrics.stringWidth(label,'B',10),H-y+10),relative=0)
data={(r['panel'],r['subset'],r['model']):r for r in read('scores')}
def point(panel,subset='all',model='candidate'):
    return data[panel,subset,model]
def pct(v):
    return ('%+.2f%%' % (100*(float(v)-1))).replace('-','−')
def interval(d):return pct(d['lo'])+' to '+pct(d['hi'])
header(1,'Issued USGS forecasts')
title('No evidence of a 30% gain over USGS')
txt(44,114,'Weekly M4+ aftershocks    /    47 historical forecasts    /    8 event weeks','R',12.8,gray)
rect(44,134,524,84,pale)
txt(57,160,'Keep USGS as the operational reference.','B',15,teal)
wrap(57,182,'The new correction gained 0.76% overall but lost 3.96% on the later 22 forecasts. Removing its most favorable week turns the overall result into a 1.02% loss. These data do not establish a durable advantage.',492,size=11,leading=14)
sub(248,'Gain over the issued USGS probability')
txt(44,267,'Dots show estimates. Lines show paired 95% intervals. The dashed line marks the goal.','R',10.5,gray)
def axis(r):return 164+(r+.20)*694
for tick in [-.2,-.1,0.,.1,.2,.3]:
    x=axis(tick)
    if tick==.3:pdf.setDash(3,2)
    line(x,283,x,381,ember if tick==.3 else gray if tick==0 else hair,1 if tick==0 else .65)
    pdf.setDash()
    txt(x-9,397,('%d%%'%round(100*tick)).replace('-','−'),'B',9.6,ember if tick==.3 else gray)
for idx,(name,label) in enumerate([('all','All 47'),('earlier','Earlier 25'),('later','Later 22')]):
    row=point('issued',name)
    y=300+32*idx
    c=teal if name!='later' else ember
    txt(44,y+3,label,'B',10)
    txt(149,y+3,pct(row['gain']),'B',10,c,True)
    a,b,d=[axis(float(row[k])-1) for k in ['lo','hi','gain']]
    line(a,y,b,y,c,1.8)
    for x in (a,b):line(x,y-4,x,y+4,c,1.35)
    dot(d,y,4.2,c)
rows=[['All 47 forecasts','Gain','95% interval','Brier loss']]
for label,k in [('Issued USGS','USGS'),('Original learned ETAS','learned'),('Previous blend','p'),('New correction','candidate')]:
    r=point('issued',model=k)
    rows.append([label,pct(r['gain']) if k!='USGS' else 'Reference',interval(r) if k!='USGS' else '—','%.5f'%float(r['brier'])])
table(419,rows,[52,288,472,559],highlight=[4],h=23)
sub(564,'The gain came from quiet weeks')
wrap(44,586,'Relative to USGS, the model assigned 6.04% more probability to the outcome on 39 quiet weeks and 21.48% less on the eight weeks with an M4+ event, using geometric means. The earlier and later subsets have both been studied before. No new issued comparison was available.',size=10.9,leading=14.7)
sub(653,'Why the goal is so demanding')
wrap(44,674,'Gain is the ratio of geometric mean probabilities assigned to what happened, minus one. A perfect forecast could gain at most 32.47% on these weeks. A 30% gain requires 98.14% geometric mean probability on the realized outcomes. This limit changes with the sample.',size=10.9,leading=14.7)
pdf.showPage()
header(2,'Separate catalog experiment')
title('Fewer high-confidence errors')
txt(44,114,'521 separate simulated forecasts    /    2025–26    /    77 event weeks','R',12.8,gray)
rect(44,134,524,82,pale)
txt(57,159,'The correction gained 0.85% over our previous blend.','B',14.5,teal)
wrap(57,181,'The 95% interval runs from −0.18% to +1.96%. The catalogs supply events for a replay without issued USGS forecasts. Neither the replay nor its uncertainty interval measures an advantage over USGS.',492,size=11,leading=14)
sub(246,'Did the change hold up across sequences?')
rows=[['Replay sample','Weeks','M4+ weeks','Gain','95% interval']]
for label,k in [('All eligible','all'),('2025','2025'),('2026','2026'),('M4.95+ mainshocks','large')]:
    r=point('validation',k)
    rows.append([label,r['n'],r['hits'],pct(r['gain']),interval(r)])
table(261,rows,[52,250,339,408,558],highlight=[1],h=22)
wrap(44,393,'The model gave the realized outcome under 5% probability in 2 weeks, down from 16. Brier loss fell from 0.10027 to 0.09854. Expected event weeks rose from 62.35 to 76.92, close to 77 observed. The model overestimated in 2025 and underestimated in 2026.',size=10.9,leading=14.5)
sub(463,'What went into the model')
wrap(44,485,'Twelve agents proposed separate corrections. Two passed the development rules. The fixed mixture gives 50% to rare-event logistic calibration from medical statistics, 25% to a weather-inspired adjustment for zero counts and 25% to the previous ETAS and Omori blend.',size=10.9,leading=14.7)
wrap(44,542,'Training used 2,054 earlier sequences. Each development forecast used only prior years with a 28-day waiting period. We fixed the weights before the replay and fixed both sets of predictions before scoring. The 20,000 paired bootstrap draws treat the forecasts as fixed.',size=10.9,leading=14.7)
sub(610,'What would provide stronger evidence')
wrap(44,632,'Record each prediction before its week begins, preserve the original USGS product and verify every eligible week after a fixed calendar closes. Catalog revisions, local detection limits and reconstructed histories can all change the apparent skill of a replay.',size=10.9,leading=14.5)
link(695,'Weather forecasting   /   Occurrence regression and transformed amounts', 'https://github.com/cran/ensembleBMA/blob/master/R/fitBMAgamma0.R')
link(715,'Medical statistics   /   Puhr et al. on rare-event prediction', 'https://doi.org/10.1002/sim.7273')
pdf.showPage()
pdf.save()
