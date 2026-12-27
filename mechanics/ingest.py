"""Attach mechanics to development data before any optimization."""
from pathlib import Path
import sys
from .common import load,save
from .fields import join

if __name__=='__main__':
    x=load('train.csv')
    m,a=join(x[['id','ms_time','cat_end','lat','lon','depth','radius']],Path(sys.argv[1]))
    save('development_fields.csv',m)
    save('development_availability.csv',a)
