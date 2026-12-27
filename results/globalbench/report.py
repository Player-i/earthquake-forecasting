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
pdf=canvas.Canvas(str(base/'M4-global-benchmark.pdf'),pagesize=(W,H),invariant=1)
pdf.setTitle('Forecasting M4+ aftershocks | Global benchmark')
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
d={(r['panel'],r['subset'],r['model'],r['ref']):r for r in read('scores')}
rel={(r['panel'],r['model'],r['ref']):r for r in read('relative')}
def pct(x): return ('%+.2f%%'%(100*float(x))).replace('-','−')
def val(x): return '%.5f'%float(x)
header(1,'Global replay  /  2017–21')
title('How much did the model improve?')
txt(44,114,'5,464 active sequences    /    4,037 for development    /    1,427 held out','R',12.7,gray)
rect(44,132,524,84,pale)
txt(56,157,'M4+ log loss fell 6.77% against temporal ETAS.','B',15,teal)
wrap(56,179,'The primary comparison used identical M3+ histories. The model improved in every held-out year. The advantage shrank to 2.07% against spatial ETAS, and that interval includes zero. No comparison reached a 100-fold reduction.',494,size=11,leading=14.5)
sub(245,'The choice of reference matters')
txt(44,263,'Reduction in weekly log loss with 95% paired intervals. Positive values favor the new model.','R',10.3,gray)
def axis(v): return 227+(v+.02)*2430
for tick in [-.02,0,.02,.04,.06,.08,.1]:
    x=axis(tick)
    line(x,279,x,371,gray if tick==0 else hair,1 if tick==0 else .6)
    txt(x-7,386,('%d%%'%round(100*tick)).replace('-','−'),'B',9.3,gray)
for i,(key,label) in enumerate([('A_base','Temporal ETAS'),('spatial','Spatial ETAS'),('omori','Omori model')]):
    y=295+31*i
    row=rel['global','A',key]
    txt(44,y+3,label,'B',10.5)
    txt(204,y+3,pct(row['reduction']),'B',10.5,teal,True)
    a,b,p=[axis(float(row[k])) for k in ('lo','hi','reduction')]
    line(a,y,b,y,teal,2)
    for x in [a,b]:line(x,y-4,x,y+4,teal,1.2)
    dot(p,y,4,teal)
sub(421,'Same M3+ histories, same target weeks')
rows=[['Test year','Weeks','M4+ weeks','ETAS loss','Model loss','Reduction']]
for k in ['2017','2018','2019','2020','2021','all']:
    r=d['global',k,'A','A_base']
    rows.append([k if k!='all' else 'All years',f"{int(r['n']):,}",r['events'],val(r['ref_loss']),val(r['loss']),pct(r['loss_reduction'])])
table(435,rows,[52,176,270,365,462,558],[6],22)
wrap(44,612,'The model expected 208.3 weeks with at least one M4+ aftershock. We observed 212. It gained on both event and quiet weeks against temporal ETAS. For 488 sequences with M4.95+ mainshocks, loss fell by 11.24%.',size=10.8,leading=14.4)
wrap(44,672,'Temporal ETAS fitted a zero magnitude effect on parent productivity. We therefore added a spatial ETAS check after fitting and before revealing outcomes. It used a Southern California fit through 2013. The 20,000 resamples use 20 calendar quarters. They cannot rule out regional dependence or catalog revisions.',size=10.45,leading=13.8,color=gray)
pdf.showPage()
header(2,'Inputs and issued forecasts')
title('What did extra data buy us?')
txt(44,114,'A fixed 48-hour history and a seven-day forecast on the same 1,427 weeks','R',12.3,gray)
rows=[['Available inputs','Log loss','vs. primary','Errors below 5%']]
for key,label in [('A','A    M3+ event histories'),('B','B    M2+ event histories'),('C','C    Recorded events down to M1'),('D','D    M3+ and plate boundaries'),('E','E    M3+ and plate motion'),('F','F    M1+ and both plate inputs'),('K','K    Counts and mainshock details')]:
    r=d['global','all',key,key+'_base']
    rows.append([label,val(r['loss']),'Reference' if key=='A' else pct(rel['global',key,'A']['reduction']),r['under5']])
table(135,rows,[53,340,436,557],[1],22.6)
wrap(44,338,'The combined model reduced loss by 1.33% relative to A, but it gave the realized outcome less than 5% probability on eight weeks versus four. Only 92 histories contained events below M2. The input comparisons also vary model weights and are exploratory.',size=10.8,leading=14.6)
wrap(44,394,'The static plate model describes boundaries and long-term motion. Verified focal mechanisms, live GPS deformation and stress histories were unavailable. Local completeness varies. All arms exclude windows crossing whole missing days.',size=10.8,leading=14.6)
sub(462,'The 47 historical USGS forecasts tell a different story')
rows=[['Period','Weeks','USGS loss','Counts model','Reduction']]
for label,period in [('All historical','all'),('Earlier','earlier'),('Later','later')]:
    r=d['issued',period,'K','USGS']
    rows.append([label,r['n'],val(r['ref_loss']),val(r['loss']),pct(r['loss_reduction'])])
table(478,rows,[52,216,325,447,558],[1],22.5)
wrap(44,591,'Only the counts model could use the available historical inputs. Its 5.12% overall loss reduction had a 95% interval of −28.25% to +28.40%. It lost to USGS on event weeks. The 1,427 global simulations add no new issued USGS pairs.',size=10.9,leading=14.5)
rect(44,647,524,82,pale)
txt(56,669,'Keep the primary model frozen for a prospective test.','B',12.1,teal)
wrap(56,690,'Archive each original forecast, its technical data and a pre-start timestamp. Require the same inputs and verify every eligible week. A 100-fold gain against temporal ETAS would require loss at or below 0.00362. The measured loss was 0.33790.',496,size=10.4,leading=13.5)
pdf.showPage()
pdf.save()
