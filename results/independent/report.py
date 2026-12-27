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
scores={(r["panel"],r["model"]):r for r in read("../training_week/historical_scores")}
ak=read("alaska")
for code,file in [('R','Sans-Regular'),('B','Sans-Bold'),('S','Serif-Bold'),('M','Mono-Regular')]:
    pdfmetrics.registerFont(TTFont(code,'/usr/share/fonts/truetype/liberation/Liberation'+file+'.ttf'))
W,H=612,792
ink='#112E41'; teal='#006B65'; gray='#476070'; hair='#CAD7DB'; ember='#A54323'; pale='#E9F4F1'; light='#F1F5F6'
os.environ['SOURCE_DATE_EPOCH']='1797897600'
pdf=canvas.Canvas(str(base/'M4-Alaska-and-transfer.pdf'),pagesize=(W,H),invariant=1)
pdf.setTitle('Forecasting M4+ aftershocks | Alaska and transfer')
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
def pct(v):return ('%+.1f%%' % (100*(float(v)-1))).replace('-','−')
def interval(d):return pct(d['lo'])+' to '+pct(d['hi'])
header(1,'Frozen forecasts')
title('One more active sequence verified')
txt(44,114,'Alaska    /    October 17–24, 2026    /    Seven-day M4+ aftershock forecast','R',13,gray)
rect(44,135,524,84,pale)
txt(58,162,'The Alaska week ended without an M4+ earthquake.','B',15,teal)
wrap(58,184,'The binary model gained 3.29% over USGS. Round 29 lost 2.50%. A low forecast wins on a quiet week. This case cannot establish how well either model anticipates an M4+ event.',492,size=11.2,leading=15)
sub(250,'What the models forecast')
rows=[['Forecaster','M4+ risk','No M4+','Gain vs USGS']]
for r,label in zip(ak[:3],['USGS issued forecast','Frozen round 29','Frozen binary round 25']):
    v=float(r['p4'])
    rows.append([label,f'{v:.4%}',f'{1-v:.4%}',('—' if r['model']=='USGS' else f"{float(r['gain'])-1:+.2%}".replace('-','−'))])
table(269,rows,[52,315,430,558],highlight=(3,),h=25)
wrap(44,392,'One M3+ aftershock had been reported at issue. USGS assigned 96.779% to a week with no M4+ event, so even a perfect forecast could gain only 3.33%. The earlier California case was also quiet. We kept the two results separate.')
sub(467,'How we verified the outcome')
wrap(44,490,'The original USGS forecast specified a 10 km circle and a week starting at noon UTC. We counted recorded earthquakes of raw magnitude 3.95 or higher within the issued area and depth limits, excluding the mainshock and its aliases. The November 24 USGS response and the later December catalog agreed. Both were collected after the 28-day waiting period.',size=11,leading=15)
wrap(44,565,'The frozen predictions preceded this check. The original models came from retrospective research. The October 24 model cutoff came after the Alaska forecast, so we evaluated its procedure only as a historical replay with 45 eligible earlier cases. That replay lost 3.20% to USGS.',size=11,leading=15)
sub(642,'Why the sample is still small')
wrap(44,664,'The updated archive contained 14,230 forecasts. After exclusions, 25 potentially relevant releases across four additional mainshocks all reached the public index after their target weeks began. The previously missing twelfth autumn release was inactive. We found no additional eligible cohort.',size=10.8,leading=15)
pdf.showPage()
header(2,'Model development')
title('The new model trails on later weeks')
wrap(44,116,'Twelve fresh agents proposed one change each. We selected on 385 simulated sequences from 2022 and 2023, excluded 23 near the boundary and held back 148 from 2024. Neither autumn case entered this process.',size=11.2,leading=15.4)
sub(187,'Separate development experiment')
wrap(44,208,'The selected forecast uses 75% of an aftershock decay model based on the mainshock magnitude and early M4+ counts, plus 25% of the learned Southern California ETAS model. On 148 later simulations, it expected 31.86 event weeks. We observed 30.',size=11.2,leading=15.4)
wrap(44,266,'It gained 3.48% over learned ETAS, with a descriptive 95% interval of −0.80% to +8.14%. These simulated forecasts used historical USGS events. The archive provided no issued USGS probability for those simulated weeks.',size=11.2,leading=15.4)
sub(335,'Frozen candidate against issued USGS forecasts')
rows=[['Historical sample','Gain','95% interval','Brier','Best possible']]
for key,label in [('all','47 active weeks'),('earlier','Earlier 25'),('later','Later 22')]:
    r=scores[key,'candidate']
    rows.append([label,pct(r['gain']),interval(r),f"{float(r['brier']):.4f}",pct(r['ceiling'])])
table(353,rows,[52,234,372,444,558],highlight=(1,),h=25)
wrap(44,477,'These weeks were already studied. The starting learned model gained 3.11% over USGS overall, ahead of the new candidate at 2.52%. The candidate gained 3.07 log-score units on 39 quiet weeks and lost 1.90 on eight event weeks. Its Brier loss of 0.0759 was lower than USGS at 0.0842 but above the starting model at 0.0740.',size=11,leading=15)
sub(559,'Decision and limits')
wrap(44,581,'Keep USGS as the operational reference. Gain compares the geometric mean probability assigned to what occurred. The USGS mean was 75.49% across all 47 weeks, putting the absolute ceiling at +32.47%. A 50% gain would require more than 100% probability for the correct outcome. Further tuning on these weeks cannot reach that goal.',size=10.8,leading=14.7)
link(662,'USGS operational aftershock forecasts    /    original forecast product','https://earthquake.usgs.gov/product/oaf/aka2026ukynnb/us/1792235834421/forecast.json')
link(680,'USGS ComCat    /    archived November 24 response','https://github.com/KarakozN111/Data-Collection-SIS2/blob/04a16ca9d414b4d76262f58008427071f37b069d/data/raw_response.json')
link(698,'December catalog cross-check    /    Astrorafy archive','https://github.com/Astrorafy/seismic-data-pipeline/actions/runs/50908403592')
link(716,'Development input    /    historical ComCat tables','https://github.com/Vaishu2524/quake-pipeline/tree/0c2a46b972c14922c10f7d6cc182331586239e6a/data/events')
pdf.showPage()
pdf.save()
