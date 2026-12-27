"""Follow pinned ComCat versions. Do not advance to another forecast after exclusions."""
import csv
import json
from pathlib import Path
import sys

from .discover import discover
from forecast_v523.fetch import products, check
from forecast_v523.download import download

def select(folder):
    for event in discover(folder):
        origin = json.loads((folder/(event+".json")).read_bytes())["properties"]["time"]
        versions = products(event,folder)
        available = [p for p in versions if p["source"]=="us" and p["status"]=="UPDATE"
                     and 47*3600000 <= int(p["updateTime"])-origin <= 49*3600000]
        if not available:
            print("No 48h release",event)
            continue
        p = min(available,key=lambda p:int(p["updateTime"]))
        row = dict(event=event,vid=f"{event}/{p['updateTime']}",source="us",code=p["code"],
                   update_time=str(p["updateTime"]),t0="")
        record = check(row,versions)
        if record["status"]!="ok":
            raise ValueError("Invalid version")
        yield record

if __name__=="__main__":
    directory = Path(sys.argv[1])
    rows = list(select(directory))
    with (directory/"index.csv").open("x") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    download(directory/"index.csv",directory/"products",directory/"digest.csv")
