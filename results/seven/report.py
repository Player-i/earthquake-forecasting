"""Render the locked scores as a three-page PDF using ReportLab and Liberation fonts."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import csv, math
root=Path(__file__).resolve().parent
for k,name in [('R','Sans-Regular'),('B','Sans-Bold'),('S','Serif-Bold'),('M','Mono-Regular')]:
    pdfmetrics.registerFont(TTFont(k,'/usr/share/fonts/truetype/liberation/Liberation'+name+'.ttf'))
titles={'ComCat_25':'ComCat','SCEDC_30':'SCEDC','SCEDC_25':'SCEDC','SCEDC_20':'SCEDC',
        'WHITE_06':'WHITE','SanJac_10':'QTM San Jacinto','SaltonSea_10':'QTM Salton Sea'}
with (root/'summary.csv').open() as f:
    data={(r['catalog'],int(r['target'])):r for r in csv.DictReader(f) if r['period']=='test'}
ink='#112C42'; accent='#006B63'; orange='#AF4C27'; gray='#486276'; light='#F0F5F7'; line='#CCDAE0'; pale='#E4F4F0'
p=Canvas(str(root/'EarthquakeNPP-seven-review.pdf'),pagesize=(612,792),invariant=1)
p.setTitle('Does V3 improve ETAS with the same earthquake history?')
p.setAuthor('Earthquake forecasting research')
def text(x,y,t,font='R',size=10,col=ink,right=False):
    if right:x-=pdfmetrics.stringWidth(t,font,size)
    assert x>0 and x+pdfmetrics.stringWidth(t,font,size)<612,(x,t)
    p.setFont(font,size);p.setFillColor(HexColor(col));p.drawString(x,792-y,t)
def rule(x,y,X,Y,col=line,w=.6):
    p.setLineWidth(w);p.setStrokeColor(HexColor(col));p.line(x,792-y,X,792-Y)
def box(x,y,w,h,col):
    p.setFillColor(HexColor(col));p.rect(x,792-y-h,w,h,fill=1,stroke=0)
def para(y,s,limit=3,x=41,w=530,size=10.5,lead=14,col=ink):
    lines=simpleSplit(s,'R',size,w)
    assert len(lines)<=limit,(y,lines)
    for i,t in enumerate(lines):text(x,y+lead*i,t,'R',size,col)
def frame(i,label):
    box(41,32,20,4,accent)
    text(41,54,'EARTHQUAKE FORECASTING     /     MATCHED HISTORY','B',9,accent)
    text(571,54,label,'B',9,gray,True)
    rule(41,746,571,746)
    text(41,763,'EarthquakeNPP     /     Historical replay     /     Joint regional likelihood','R',8.8,gray)
    text(571,763,f'0{i}    /    03','B',9,accent,True)
def ratio(r):return f'{float(r):.3f}×'
def ci(r):
    if not r['lower']:return 'Withheld'
    return f"{float(r['lower']):.3f}–{float(r['upper']):.3f}"
def num(r):return f"{int(r['n']):,}"
def coeff(k,a):return float(data[k,3][a])
def row(y,k,mag):
    r=data[k,mag]
    text(41,y,titles[k],'B',10)
    text(169,y,'M'+r['history']+'+','R',9.7,gray,True)
    text(216,y,num(r),'M',9.7,ink,True)
    text(287,y,ratio(r['vs_standard']),'M',9.7,ink,True)
    text(368,y,ratio(r['vs_calibrated']),'B',10.5,accent if float(r['vs_calibrated'])>1 else orange,True)
    return r
def headings(y):
    text(41,y,'Catalog','B',9,gray)
    for pos,s in [(169,'History'),(216,'Events'),(287,'Standard'),(368,'Calibrated')]:text(pos,y,s,'B',9,gray,True)
    rule(41,y+7,571,y+7)
frame(1,'PRIMARY RESULT     /     M3+')
text(41,94,'Does V3 still improve ETAS?','S',27)
strong=[k for k in titles if coeff(k,'lower')>1]
higher=[k for k in titles if coeff(k,'vs_calibrated')>1]
assert (len(higher),len(strong))==(5,4)
para(120,f'With identical prior reports, V3 scored above recalibrated ETAS in five of seven configurations. In four, the paired 95% interval was entirely above one. Three of those comparisons share the same Southern California targets.',3,size=11.3,lead=15)
box(41,174,530,61,pale)
text(54,194,'The original Southern California question','B',11,accent)
para(212,'When both models saw M2+ histories, V3 achieved 1.571× the likelihood per M3+ event of recalibrated ETAS. With both restricted to M3+, the ratio was 1.264×.',2,54,503,10.5,14)
text(41,264,'V3 likelihood per target relative to each ETAS reference','B',13)
para(284,'Values above 1 favor V3. The plot and paired intervals use the recalibrated reference.',1,size=10,col=gray)
headings(311)
text(571,311,'Calibrated 95% interval','B',9,gray,True)
X=lambda z:382+(z-.5)*85
for i,k in enumerate(titles):
    y=338+28*i
    r=row(y,k,3)
    a,l,h=map(float,[r['vs_calibrated'],r['lower'],r['upper']])
    assert .50<=l<h<=1.84,(k,l,h)
    tone=accent if l>1 else gray
    rule(X(1),y-17,X(1),y+11,gray,.65)
    rule(X(l),y-3,X(h),y-3,tone,1.6)
    p.setFillColor(HexColor(tone));p.circle(X(a),792-y+3,3.1,fill=1,stroke=0)
    text(571,y,ci(r),'R',9.5,ink,True)
rule(41,519,571,519)
text(X(1)-6,532,'1.0','R',8,gray)
text(41,555,'Where the evidence is weakest','B',13)
para(576,'WHITE and QTM San Jacinto favored recalibrated ETAS on the point estimate. Salton Sea favored V3, but removing its most favorable six consecutive blocks reversed the result. All three primary intervals include a tie.',3)
text(41,637,'What the comparison measures','B',13)
para(658,'The ratio exponentiates the difference in joint time and location log likelihood per target. Both models pay for expected events throughout the forecast window, including quiet time. A ratio of 1.571 does not mean 57.1% more earthquakes were predicted correctly.',3)
para(716,'Pointwise intervals use 10,000 paired resamples of two adjacent 30-day blocks. Catalogs overlap in space and time. No pooled estimate is reported.',2,size=9.2,lead=12,col=gray)
p.showPage()
frame(2,'SECONDARY RESULT     /     M4+')
text(41,94,'Larger events carry more uncertainty','S',24.2)
para(120,'The M4+ extension uses exactly the same histories, windows and evaluation code as the M3+ comparison. Only the magnitude of the target changes. Sparse regions provide little information about performance on larger events.',3,size=11,lead=15)
headings(191)
text(484,191,'Calibrated 95% interval','B',9,gray,True)
text(571,191,'V3 expected','B',9,gray,True)
for i,k in enumerate(titles):
    y=218+i*24
    r=row(y,k,4)
    text(484,y,ci(r),'R',10,ink,True)
    text(571,y,f"{float(r['v3_expected']):,.1f}",'M',10,ink,True)
rule(41,374,571,374)
para(392,'Expected counts integrate the forecast over each window. Salton Sea’s interval is withheld because too many resamples contained no M4+ event. Each QTM catalog had just three M4+ targets.',2,size=9.5,lead=13,col=gray)
text(41,440,'What was held fixed','B',13)
para(461,'Both arms received the same prior events and the same geographic boundary. Earlier reports in a test period updated history only after their origin time. Current events, simultaneous reports and later observations were excluded from each prediction.',3)
para(514,'The original V3 tree settings were applied without tuning. Standard ETAS used the training frequency of events reaching the target. Recalibrated ETAS also fitted background and triggering amplitudes specifically for each magnitude target.',3)
text(41,573,'Official test windows','B',13)
for i,(a,b) in enumerate([('ComCat','1 Jan 2007 – 17 Jan 2020'),('SCEDC, all three cutoffs','1 Jan 2014 – 1 Jan 2020'),
                           ('WHITE','1 Jan 2017 – 1 Jan 2021'),('Both QTM regions','1 Jan 2016 – 1 Jan 2018')]):
    text(41,594+16*i,a,'B',10)
    text(254,594+16*i,b,'R',10)
text(571,594,'UTC, end excluded','R',9.3,gray,True)
box(41,662,530,69,light)
text(54,681,'Interpretation','B',10.7,accent)
para(699,'Earlier experiments had already examined these calendar periods. The model lock protects this rerun from test-driven fitting. A prospective claim still needs predictions recorded before new earthquakes occur.',2,54,502,10,13)
p.showPage()
frame(3,'INTERPRETATION    /    SMALLER EARTHQUAKES')
text(41,94,'How much did smaller events explain?','S',24)
para(121,'Allowing ETAS to use the same smaller events closed about half of V3’s original log-likelihood advantage in ComCat and Southern California. It closed all of the apparent advantage in WHITE and QTM San Jacinto.',3,size=11.2,lead=15)
text(41,190,'Keep V3 fixed and change the history available to ETAS','B',13)
para(209,'The first ratio limits recalibrated ETAS to M3+ history. The second gives both models the listed history. Both comparisons forecast the same M3+ targets in each row.',2,size=10,col=gray)
text(41,255,'Catalog','B',9,gray)
for pos,s in [(191,'V3 history'),(305,'ETAS limited to M3+'),(425,'Equal histories'),(571,'Original log gap closed')]:
    text(pos,255,s,'B',9,gray,True)
rule(41,263,571,263)
for i,k in enumerate([j for j in titles if j!='SCEDC_30']):
    r=data[k,3]
    y=285+i*27
    text(41,y,titles[k],'B',10.4)
    text(191,y,'M'+r['history']+'+','R',10.4,gray,True)
    text(305,y,ratio(r['unequal_history_ratio']),'M',10.4,ink,True)
    text(425,y,ratio(r['vs_calibrated']),'B',10.8,accent if float(r['vs_calibrated'])>1 else orange,True)
    text(571,y,f"{100*float(r['share_log_gap_closed']):.1f}%",'M',10.4,ink,True)
rule(41,434,571,434)
para(454,'A value above 100% means that matching the history reversed the point estimate. SCEDC with M3+ history is already matched. It has no information gap to close.',2,size=9.7,col=gray)
box(41,499,530,86,pale)
text(54,521,'Why limit the claim to specific catalogs?','B',11,accent)
para(540,'At Salton Sea, restricting ETAS to M3+ creates an apparent 50-fold advantage. With matched histories, V3 scores 1.253× and the interval spans a tie. The large initial ratio mainly reflects what the restricted reference could observe.',3,54,502,10.5,14)
text(41,616,'How the gap is calculated','B',13)
para(636,'Divide the improvement in ETAS log likelihood from using the smaller events by the original difference between V3 and M3-only ETAS. Refit the ETAS kernel and target calibration at each cutoff. These percentages describe the specified models and observations.',3)
para(700,'Methods and data sources are in seven/README.md. The accompanying score tables include both exposure estimates, longer-block intervals, and the effect of removing each result’s most favorable six-block period.',3,size=9.6,col=gray)
p.showPage();p.save()
