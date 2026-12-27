"""Generate the four-page PDF with ReportLab 4.4 and Liberation fonts."""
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
scores={(r["panel"],r["model"]):r for r in read("scores")}
cases=read("cases")
for code,file in [('R','Sans-Regular'),('B','Sans-Bold'),('S','Serif-Bold'),('M','Mono-Regular')]:
    pdfmetrics.registerFont(TTFont(code,'/usr/share/fonts/truetype/liberation/Liberation'+file+'.ttf'))
W,H=612,792
ink='#112E41'; teal='#006B65'; gray='#476070'; hair='#CAD7DB'; ember='#A54323'; pale='#E9F4F1'; light='#F1F5F6'
os.environ['SOURCE_DATE_EPOCH']='1797811200'
pdf=canvas.Canvas(str(base/'M4-chronological-review.pdf'),pagesize=(W,H),invariant=1)
pdf.setTitle('Forecasting M4+ aftershocks | Chronological review')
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
    txt(44,765,'RESEARCH BRIEF     /     21 DEC 2026     /     RETROSPECTIVE ANALYSIS','B',8.2,gray)
    txt(568,765,f'{num}    /    4','B',9,teal,True)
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
def pct(v):return ('%+.1f%%' % (100*(float(v)-1))).replace('-','−')
def interval(d):return pct(d['lo'])+' to '+pct(d['hi'])
header(1,'Decision')
title('Forecasting M4+ aftershocks')
txt(44,115,'What changed when each forecast could learn only from earlier weeks?','R',14,gray)
rect(44,139,524,92,pale)
txt(58,165,'Keep USGS as the operational reference.','B',16,teal)
wrap(58,187,'The new search reduced extreme errors. Across 47 historical forecasts its gain was only 0.8%, with uncertainty spanning losses and gains. The one additional verified week had no M4+ shock.',490,size=11.3,leading=15.3)
sub(264,'Two frozen models on one newly verified week')
wrap(44,285,'The California sequence ci41572064 was already active when the seven-day forecast began on November 5, 2026 at 19:00 UTC. One M3+ aftershock had been reported. The week ended on November 12 at 19:00 UTC without an M4+ earthquake in the issued volume.')
table(341,[['Forecast','M4+ probability','No M4+ probability','Gain vs USGS'],
           ['USGS issued forecast','3.407%','96.593%','—'],
           ['Frozen round 29','0.6164%','99.3836%','+2.89%'],
           ['Frozen binary round 25','0.00175%','99.99825%','+3.53%']],[52,315,453,558])
wrap(44,467,'The archive could verify one of two pending cases. This result rewards a lower probability on a quiet week. It cannot tell us which model better anticipates an M4+ earthquake. Both models were fixed before this check. The new search never used this outcome.')
sub(543,'Why 50% is beyond this benchmark')
wrap(44,565,'We compare the geometric mean probability assigned to what happened. A model cannot assign more than 100% to the correct outcome. To beat USGS by 50%, the USGS geometric mean probability would have to be at most two thirds.')
table(619,[['Sample','USGS geometric mean','Best possible gain'],
           ['All 47 historical weeks','75.49%','+32.47%'],
           ['22 later historical weeks','68.23%','+46.56%'],
           ['One California week','96.59%','+3.53%']],[52,390,558],h=24)
pdf.showPage()
header(2,'Chronological evidence')
title('The historical advantage is uncertain')
wrap(44,116,'Each of the 47 active mainshocks contributes one forecast. Eight weeks had an M4+ earthquake. The new search chose among 30 proposals using only outcomes that had matured at the time. The starting point was the earlier Southern California ETAS transfer.')
sub(188,'Geometric probability gain over USGS')
txt(44,207,'Paired point estimates and descriptive 95% intervals across all 47 weeks','R',10.5,gray)
plot=lambda v:197+((float(v)-1)*100+52)*3.65
for t in [-50,-40,-30,-20,-10,0,10,20]:
    a=plot(1+t/100)
    line(a,224,a,353,gray if not t else hair,1.2 if not t else .45)
    txt(a-10,368,(str(t)+'%').replace('-','−'),'R',8.7,gray)
for j,(key,name) in enumerate([('SCEDC30','Starting model'),('prior29','29-round replay'),('prior25','25-round binary replay'),('rolling','New search')]):
    d=scores['all',key]; y=241+j*32
    c=teal if key=='rolling' else ember if key=='prior25' else gray
    txt(44,y+4,name,'B' if key=='rolling' else 'R',11,c)
    line(plot(d['lo']),y,plot(d['hi']),y,c,2)
    dot(plot(d['gain']),y,4,c)
    txt(565,y+4,pct(d['gain']),'B',11,c,True)
wrap(44,398,'The two older searches were rebuilt at each cutoff using eligible earlier outcomes. Their original proposals had already been informed by historical research. These replays differ from the fixed models on page 1.',font='R',size=10.5,leading=14,color=gray)
sub(463,'What happened in the later period?')
rows=[['January to September 2026','Gain','95% interval','Brier score']]
for key,name in [('USGS','USGS'),('SCEDC30','Starting model'),('rolling','New search, updating'),('jan_fixed','January weights kept fixed')]:
    d=scores['later',key]
    rows.append([name,pct(d['gain']) if key!='USGS' else '—',interval(d) if key!='USGS' else '—',f"{float(d['brier']):.4f}"])
table(480,rows,[52,294,461,558],highlight=(3,),h=24)
wrap(44,625,'Twenty-three earlier outcomes were mature by January 1. The fixed version used those same weights for all 22 later forecasts. The updating version added outcomes as they matured. Neither version beat USGS in this period. Lower Brier scores are better.')
wrap(44,695,'The historical archive had already been studied. Bootstrap intervals resample paired forecasts and omit uncertainty from earlier model development. They do not establish prospective performance.',font='R',size=10.2,leading=14,color=gray)
pdf.showPage()
header(3,'Calibration')
title('Fewer extreme calls, persistent misses')
wrap(44,114,'Forecasts can be overconfident even when their average rate looks right. The eight observed M4+ weeks provide a direct check on the consequences of assigning very low probabilities.')
sub(170,'Weekly M4+ probabilities across the 47 active sequences')
dot(49,192,3.5,ember);txt(59,196,'Observed M4+','R',10,gray)
dot(169,192,3.2,'#7896A3');txt(180,196,'No M4+ observed','R',10,gray)
txt(568,196,'One dot per forecast','R',10,gray,True)
for k in range(6):
    x=184+73*k
    line(x,214,x,355,hair,.55)
    txt(x-7,371,str(k*20)+'%','R',9,gray)
for j,(key,name) in enumerate([('USGS','USGS'),('prior25','Binary replay'),('rolling','New search')]):
    y=238+47*j
    txt(44,y+4,name,'B' if j==2 else 'R',10.8,teal if j==2 else ink)
    line(184,y,549,y,hair,.6)
    for sign in (0,1):
        for i,r in enumerate(cases):
            if int(r['y4'])!=sign: continue
            xx=184+365*float(r[key])
            yy=y+((i*13)%11-5)*2.6
            dot(xx,yy,3.3 if sign else 2.3,ember if sign else '#7896A3')
txt(44,392,'Vertical spacing separates dots. The horizontal position gives the forecast probability.','R',9.8,gray)
rows=[['All 47 active weeks','Expected hits','Below 1%','Above 99%','Slope','Brier']]
cal={r['model']:r for r in read('calibration')}
for key,name in [('USGS','USGS'),('SCEDC30','Starting model'),('prior29','29-round replay'),('prior25','Binary replay'),('rolling','New search')]:
    d=scores['all',key]
    rows.append([name,f"{float(d['expected']):.2f}",d['under_01'],d['over_99'],f"{float(cal[key]['slope']):.2f}",f"{float(d['brier']):.4f}"])
table(411,rows,[52,260,347,430,500,558],highlight=(5,),h=22.5)
wrap(44,568,'A logistic calibration slope near 1 is desirable. A low slope suggests that predictions are too extreme. The estimate is imprecise with so few events. The binary replay gave the observed outcome less than 5% probability four times. The new procedure did so zero times.',size=10.7,leading=14.7)
sub(641,'What still goes wrong')
wrap(44,663,'The new model gained 3.41 log-score units on the 39 weeks without M4+ events and lost 3.05 on the eight with events. For us7000srjx the new forecast was 7.8%, above the binary replay’s 0.19% but well below USGS at 47.61%. An M4+ occurred. Removing the single most favorable historical case takes overall gain to −1.8%.',size=10.9,leading=15)
pdf.showPage()
header(4,'Methods and reproducibility')
title('How to interpret the evidence')
def section(y,label,body):
    sub(y,label)
    return wrap(44,y+20,body,size=10.75,leading=14.4)+22
t=section(122,'Target and score','Use the earliest eligible issued USGS weekly launch per mainshock at 1–7 days. Require at least one M3+ aftershock by the catalog cutoff and public indexing before the week. Count earthquakes at magnitude 3.95 or higher under published rounding, within the original circle, inclusive depth limits and half-open week. Exclude mainshock aliases. If q is the assigned probability of the observed binary outcome, gain is exp(mean(log(q model) − log(q USGS))) − 1. Clip forecasts to [0.000001, 0.999999] for scoring.')
t=section(t,'Model selection','The starting Southern California fit uses observations through 2013. Missing event-level histories were approximated from issued counts, so exact input parity with USGS is unverified. Each of 30 agents proposed one fixed probability model. We locked the proposals and applied them in order. Each cutoff could use only weeks that ended at least 28 days earlier. We mixed probabilities with the starting model, requiring a log-score gain after removing the most favorable training case and no increase in Brier loss. All evaluation cases were retained.')
t=section(t,'Uncertainty and limits','The 25 earlier cases span December 2024 through November 2025. December 2025 stayed excluded. The 22 later cases span January through September 2026. The paired bootstrap used 20,000 resamples of overlapping time and space groups, each a singleton here. The historical catalog includes revisions. The California check used a separate December 10, 2026 snapshot. The 16.9 km query covered the full 10 km target and the data arrived 28 days and nearly five hours after week end. A mature Alaska response was unavailable.')
t=section(t,'Next independent test','Keep USGS and the original Southern California model as references. Register all eligible launches for a fixed new period before seeing outcomes. Save original products, public timestamps and both forecasts. Keep other reserved studies separate. Wait for complete verification, then report every eligible active case and uncertainty. This study gives no basis for an operational switch or a 50% claim.')
sub(t,'Source records and audit')
link(t+21,'USGS operational aftershock forecasts    /    original probability bins','https://earthquake.usgs.gov/data/oaf/')
link(t+38,'ANSS Comprehensive Earthquake Catalog    /    recorded outcomes','https://earthquake.usgs.gov/data/comcat/')
link(t+55,'Historical archive    /    SciScape 06f1084f','https://sciscape.io/p/06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2')
link(t+72,'December 10 snapshot    /    tjnewton, llm-aftershock-forecast, fa7388d1','https://github.com/tjnewton/llm-aftershock-forecast/tree/fa7388d1d9da2fa06257f6b9c1810a29da1f144e/data/raw/snapshots/20261210T2355Z/catalog')
txt(44,t+98,'Run python -m chron.audit at the package root to reproduce the historical comparison.','R',9.9,gray)
print('Last baseline',t+98)
pdf.showPage()
pdf.save()
