"""Apply the frozen correction to a new batch of issued USGS observations."""
import argparse
from pathlib import Path

from oaf.forecast import issues
from oaf.transfer import run
from . import freeze
from .search import digest, OUT


def forecast(source,output,workers):
    if output.exists() or workers<1:
        raise ValueError("Use a new output path and at least one worker")
    locked=freeze.verify()
    x,h=issues(source)
    b=run(x,workers=min(workers,len(x)))
    records=x.merge(b,on="id",validate="one_to_one")
    rows=freeze.forecasts(records,freeze.read("parameters"),locked["weights"])
    rows["input_sha256"]=h
    rows["lock_sha256"]=digest(OUT/"lock.json")
    rows.to_csv(output,mode="x",index=False)
    print(len(rows),"weekly forecasts,",int(rows.active.sum()),"active. SHA-256",digest(output))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    forecast(args.input,args.output,args.workers)
