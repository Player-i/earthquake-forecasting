"""Two-page research note. Run using Python with ReportLab and Liberation fonts."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root=Path(__file__).resolve().parent
for short,face in [('R','Sans-Regular'),('B','Sans-Bold'),('T','Serif-Bold'),('M','Mono-Regular')]:
    pdfmetrics.registerFont(TTFont(short,'/usr/share/fonts/truetype/liberation/Liberation'+face+'.ttf'))
def load(name):
    with (root/(name+'.csv')).open() as f: return list(csv.DictReader(f))
scores={(r['panel'],r['model']):r for r in load('scores')}
pairs={(r['panel'],r['model'],r['reference']):r for r in load('comparisons')}
c=Canvas(str(root/'M4-mechanics-review.pdf'),pagesize=(612,792),invariant=1)
c.setTitle('M4+ forecasts | Testing fault mechanics, deformation and stress')
c.setAuthor('Earthquake forecasting research')
ink='#122D42'; muted='#496173'; teal='#086B64'; rust='#AB4326'; hair='#CDDADF'; tint='#E9F3F1'; gray='#F1F5F7'
def txt(x,t,s,face='R',size=10,color=ink,align='l'):
    width=pdfmetrics.stringWidth(s,face,size)
    if align=='r': x-=width
    if align=='c': x-=width/2
    assert 0<x and x+width<612,(s,x,width)
    c.setFillColor(HexColor(color));c.setFont(face,size);c.drawString(x,792-t,s)
def rule(x,u,y,v,color=hair,w=.6):
    c.setStrokeColor(HexColor(color));c.setLineWidth(w);c.line(x,792-u,y,792-v)
def rect(x,t,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,792-t-h,w,h,fill=1,stroke=0)
def body(x,t,s,width=526,size=10.5,step=14,limit=4,col=ink):
    lines=simpleSplit(s,'R',size,width)
    assert len(lines)<=limit,(lines,t)
    for j,line in enumerate(lines):txt(x,t+j*step,line,'R',size,col)
def start(n,topic):
    rect(42,32,23,4,teal)
    txt(42,55,'EARTHQUAKE FORECASTING    /    RESEARCH NOTE','B',9,teal)
    txt(570,55,topic,'B',9,muted,'r')
    rule(42,748,570,748)
    txt(42,766,'GLOBAL M4+    /    Seven-day binary log loss    /    Retrospective research','R',8.5,muted)
    txt(570,766,f'0{n}    /    02','B',9,teal,'r')
def section(t,label):
    txt(42,t,label,'B',13)
def pct(z):
    return f'{100*float(z):+.2f}%'.replace('-','−')
def ll(p,m): return f"{float(scores[p,m]['loss']):.5f}"
start(1,'RESULTS    /    MODEL DECISION')
txt(42,96,'Keep the previous M4+ model','T',27)
body(42,122,'The challenger beat temporal ETAS, tied spatial ETAS within uncertainty and lost to our previous model. The historical USGS comparison is inconclusive. No comparison approached 100-fold lower loss.',size=11.3,step=15,limit=3)
rect(42,160,528,66,tint)
for x,num,label in [(55,'692','unused global sequences'),(235,'64','weeks with M4+'),(402,'98.0','weeks forecast with M4+')]:
    txt(x,191,num,'B',21,teal);txt(x,211,label,'R',10,ink)
section(255,'How much lower was the challenger’s loss?')
txt(42,274,'Positive values favor the challenger. Lines show paired 95% bootstrap intervals.','R',10,muted)
for x,s in [(42,'Reference'),(224,'Ref. loss'),(300,'Change'),(558,'95% interval')]:
    txt(x,302,s,'B',9,muted,'l' if x==42 else 'r')
rule(42,309,570,309)
for i,(name,k) in enumerate([('Temporal ETAS','temporal'),('Spatial ETAS','spatial'),('Previous model','parent'),('ETAS + physical inputs','enhanced_ETAS')]):
    a=pairs['pooled','selected',k];y=328+27*i
    txt(42,y,name,'R',10.4)
    txt(224,y,ll('pooled',k),'M',10,ink,'r')
    color=teal if float(a['reduction'])>0 else rust
    txt(300,y,pct(a['reduction']),'B',10.4,color,'r')
    X=lambda n:350+465*float(n)
    rule(X(0),y-14,X(0),y+12,muted,.65)
    rule(X(a['lower']),y-4,X(a['upper']),y-4,color,1.6)
    c.setFillColor(HexColor(color));c.circle(X(a['reduction']),792-y+4,3.2,fill=1,stroke=0)
    txt(565,y,pct(a['lower'])+' to '+pct(a['upper']),'R',9.5,ink,'r')
rule(42,421,570,421)
txt(350,434,'0','R',8,muted,'c')
body(42,451,'The challenger scored 0.22911 nats per sequence. A 100-fold gain over spatial ETAS would require 0.00230 or less. Removing the single best case reversed the small advantage over spatial ETAS.',limit=3)
section(505,'The two global samples differed sharply')
body(42,526,'In 2017–21, 62 of 486 weeks had an M4+ event. Loss was 6.94% below temporal ETAS and 3.26% below spatial ETAS. These sequences had sufficient M3+ history but lacked the earlier small-event supplement.',limit=3)
body(42,568,'In 2024, only 2 of 206 weeks had an M4+ event. Every remaining trigger was below M4.95 after removing prior studies. Two exclusions depended on later overlaps. Loss was 19.05% higher than spatial ETAS. Treat this sample as selected.',limit=3)
rect(42,617,528,93,gray)
txt(55,639,'Issued USGS forecasts    /    47 previously studied decisions, 8 event weeks','B',11)
body(55,660,'Using early counts in place of individual event times, the challenger scored 0.27125 versus 0.28116 for USGS. The estimated 3.52% reduction ranged from −28.43% to +25.97%. Transferred ETAS scored 0.25809. No new eligible USGS forecast was verified.',497,10.4,14,3)
txt(42,732,'Intervals use 20,000 paired draws by origin quarter globally and by sequence for issued decisions.','R',9,muted)
c.showPage()
start(2,'METHODS    /    PHYSICAL DATA')
txt(42,96,'What the new data contributed','T',26)
body(42,121,'The nine proposals were developed without access to validation results. Only one passed the selection rules. It combined fault regime with early activity, magnitude, depth and a probability adjustment.',limit=3)
section(175,'Physical coverage on the 692 new sequences')
for i,(label,num,description) in enumerate([
 ('Fault mechanisms',677,'Pre-2002 Global CMT analogues within 300 km'),
 ('GPS velocities',365,'A local fit from at least four ITRF2000 sites'),
 ('Geodetic strain grid',618,'GEM GSRM v2.1 within 30 km, used from 2015'),
 ('Static stress estimate',669,'Elastic calculation from historical fault sources'),
 ('Regional stress maps',0,'No match in location and publication time')]):
    y=201+i*25
    txt(42,y,label,'B',10)
    rect(177,y-8,99,7,gray)
    if num:rect(177,y-8,num/692*99,7,teal)
    txt(305,y,str(num),'M',9.5,ink,'r')
    txt(320,y,description,'R',9.5,muted)
rule(42,315,570,315)
body(42,335,'The historical model estimates stress on an assumed receiver fault. It cannot measure the stress change from the current mainshock. The five daily GPS series also had no eligible overlap. Static deformation and earlier mechanisms provide regional context.',limit=3)
section(394,'Did any one input improve the previous model?')
for x,label in [(42,'Fixed correction'),(268,'Log loss'),(367,'Reduction'),(558,'Paired 95% interval')]:
    txt(x,417,label,'B',9,muted,'l' if x==42 else 'r')
rule(42,425,570,425)
for i,(label,k) in enumerate([('Fault mechanics','fault'),('GPS and strain grid','GPS'),('Historical stress','stress'),('All physical inputs','all')]):
    y=444+22*i
    a=pairs['pooled',k,'parent']
    txt(42,y,label,'R',10.5)
    txt(268,y,ll('pooled',k),'M',10,ink,'r')
    txt(367,y,pct(a['reduction']),'B',10,teal if float(a['reduction'])>0 else rust,'r')
    txt(558,y,pct(a['lower'])+' to '+pct(a['upper']),'R',10,ink,'r')
rule(42,523,570,523)
body(42,544,'The fault-only correction suggested a small gain, with uncertainty spanning zero. These fixed diagnostics cannot be substituted for the selected forecast. No further tuning used these outcomes.',limit=3)
section(596,'Why the development gain disappeared')
body(42,617,'Round 7 lowered validation loss by 0.28% across four chronological years. In the new cases it raised the expected number of event weeks from 93.4 to 98.0. Better scores on the 64 event weeks did not offset higher losses on the 628 quiet weeks.',limit=3)
rect(42,665,528,67,tint)
txt(55,684,'Next experiment','B',11,teal)
body(55,703,'Record time-stamped USGS forecasts alongside our predictions before each target week. Test a fixed fault-only adjustment against the prior model on new sequences and retain quiet weeks.',493,10.2,13,2)
c.showPage();c.save()
