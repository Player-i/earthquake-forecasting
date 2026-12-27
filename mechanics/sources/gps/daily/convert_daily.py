"""Read public PBO IGS08 station series without any earthquake data or filtering."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import csv,math
root=Path(__file__).resolve().parent
files=sorted(root.glob('*.cwu.final_igs08.pos'))
assert len(files)==5
with open(root/'pbo_daily.csv','w',newline='') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow('station date release_date lat_ref lon_ref east_mm north_mm up_mm sigma_e_mm sigma_n_mm sigma_u_mm solution'.split())
    total=0
    for f in files:
        lines=f.read_text().splitlines()
        assert 'IGS08' in lines[0] and lines[36].startswith('*YYYYMMDD')
        sta=lines[2].split()[-1]
        lat,lon=map(float,lines[8].split()[4:6])
        lon=(lon+180)%360-180
        release=datetime.strptime(lines[6].split()[-2],'%Y%m%d').date()
        days=[]
        solutions=Counter()
        for line in lines[37:]:
            r=line.split()
            assert len(r)==25
            date=datetime.strptime(r[0],'%Y%m%d').date()
            assert date<release and (not days or date>days[-1])
            days.append(date)
            solutions[r[-1]]+=1
            v=[float(r[k])*1000 for k in (16,15,17,19,18,20)]
            assert all(math.isfinite(value) for value in v)
            w.writerow([sta,date,release,f'{lat:.10f}',f'{lon:.10f}']+[f'{s:.2f}' for s in v]+[r[-1]])
        print(sta,days[0],days[-1],len(days),(days[-1]-days[0]).days+1-len(days),solutions)
        total+=len(days)
    print('Total',total)
