"""Project only issue metadata from prior studies. Requires original project checkout."""
from .data import EV,ROOT,save,load
def export():
    from crossfield.cohort import blocked
    from .issued import DATA
    known,f=blocked(DATA)
    save(EV/'older_issued.csv',f[['vid','event','ms_time','t0','t1','reg_lat','reg_lon','radius','split']])
    reserved={a.casefold() for aliases in load(ROOT/'results/m4binary/reserved.csv').aliases for a in aliases.split('|')}
    save(EV/'aliases.json',dict(known=sorted(known),reserved=sorted(reserved)))
    save(EV/'earlier.csv',load(ROOT/'results/escalation/evaluation/previous_geometry.csv'))
if __name__=='__main__': export()
