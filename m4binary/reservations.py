"""Release metadata only. Keep other studies outside new verification."""
from hashlib import sha256
from io import BytesIO
import json
import subprocess
import pandas as pd
from .search import ROOT,OUT

COMMIT="036ca0b552a45c4dedbe0774b14c1ec6b448d29f"
PINS={"v5.43/manifest":"53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327",
      "v5.43/aliases":"e5d3fe6fe2ff16a42ccc74d58461bf02627fb3ce70a156ad0301c4d77b0d33ad",
      "v5.66/manifest":"ed8ddfbc73a22c3b0f4cb360e52508c5d7308bb42ce57bc1154f659de0e28ab8"}


def inventory():
    frames={}
    for key,pin in PINS.items():
        path=OUT/("reserved_"+key.replace("/","_")+".csv")
        raw=path.read_bytes() if path.exists() else subprocess.check_output(
            ["git","show",COMMIT+":results/"+key+".csv"],cwd=ROOT)
        if sha256(raw).hexdigest()!=pin:
            raise ValueError("Changed reservation file")
        if not path.exists():
            path.write_bytes(raw)
        frames[key]=pd.read_csv(BytesIO(raw))
    a=frames["v5.43/manifest"].query("status=='ok'").merge(frames["v5.43/aliases"],on="vid",validate="one_to_one")
    b=frames["v5.66/manifest"].query("status=='ok'").copy()
    b["aliases"]=b.mainshock_aliases.apply(lambda s:"|".join(json.loads(s)))
    r=pd.concat([a.assign(project="v5.43"), b.assign(project="v5.66")],ignore_index=True)
    if (len(a),len(b),r.event.nunique())!=(9,3,12) or not (r.index_time<r.t0).all():
        raise ValueError("Invalid reservation coverage")
    return r[["project","event","vid","aliases","index_time","t0"]]


def exclude(starts,aliases):
    # V5.25 holds every qualifying 48-hour launch in this interval.
    dt=pd.to_datetime(starts,unit="ms",utc=True)
    if ((dt>="2026-12-18")&(dt<"2027-04-01")).any():
        raise ValueError("Start inside V5.25 reserved calendar")
    blocked={name.casefold() for alias in inventory().aliases for name in alias.split("|")}
    if blocked.intersection(aliases):
        raise ValueError("Mainshock reserved by V5.43 or V5.66")


if __name__=="__main__":
    table=inventory()
    table["start_utc"]=pd.to_datetime(table.t0,unit="ms",utc=True)
    table["status"]="reserved, activity unverified, unscored"
    table.sort_values("t0").to_csv(OUT/"reserved.csv",index=False)
    print(table.groupby("project").size())
