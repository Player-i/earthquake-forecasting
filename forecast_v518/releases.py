"""Rebuild the verification manifests and target counts from SCEDC Git blobs."""
from datetime import datetime, timedelta, timezone
from hashlib import sha1, sha256
from pathlib import Path
from subprocess import check_output
import argparse
import csv
import math
import re

from forecast_v517.preflight import TIP
from .independent import SOURCES, RESULTS, DEADLINES

ROOT = RESULTS.parent
HERE = Path(__file__).resolve().parent
DAY = timedelta(days=1)
PINS = {2024:"392aa516621b47411670958a4cd449d1372ce852185c2a9be9fa60715b8a6ac7",
        2025:"d134de67cbc26a08b99b5408d54e496ae34a41fa4382437e218431bf81db6eb6"}
PARTIAL = "bad4eac2ebeaf4dfd3058881dbc73b386de2bde4"
PREFIX = "a5471f6b7831be66f67cddfe768249175de12d7b330f22764762e2394ad41704"


def git(repo,*args):
    return check_output(["git","--no-replace-objects","-C",repo,*args])


def chain(repo):
    rows = []
    expected = TIP
    for line in git(repo,"log","--first-parent","-n","840","--format=%H %T %ct %P",TIP).decode().splitlines():
        sha,tree,t,*parents = line.split()
        stamp = datetime.fromtimestamp(int(t),timezone.utc)
        if expected != sha or (rows and stamp >= rows[-1][0]):
            raise ValueError("Broken or unordered chain")
        rows.append((stamp,sha,tree))
        expected = parents[0] if parents else None
    return rows


def choose(history,cutoff):
    if history[0][0] < cutoff:
        raise ValueError("Incomplete history")
    result = next(r for r in history if r[0] < cutoff)
    if cutoff-result[0] > 36*timedelta(hours=1):
        raise ValueError("Stale tree")
    return result


def inputs(year):
    path = ROOT/f"forecast_v516/{year}.csv"
    if sha256(path.read_bytes()).hexdigest() != PINS[year]:
        raise ValueError("Changed input schedule")
    with path.open() as f:
        return list(csv.DictReader(f))


def plan(repo,history,year):
    for r in inputs(year)[::7]:
        sunday = datetime.fromisoformat(r["issue"]).replace(tzinfo=timezone.utc)
        for kind,deadline in zip(DEADLINES,(sunday+8*DAY,sunday+35*DAY,
                                           datetime(year+1,2,1,tzinfo=timezone.utc)),strict=True):
            t,sha,tree = choose(history,deadline)
            blob = git(repo,"rev-parse",f"{tree}:SCEC_DC/{year}.catalog").decode().strip()
            yield dict(week=r["issue"],deadline=kind,cutoff=deadline.isoformat(),
                       released=t.isoformat(),commit=sha,tree=tree,blob=blob)


def contents(repo,blob):
    data = git(repo,"cat-file","blob",blob)
    if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() != blob:
        raise ValueError("Git blob mismatch")
    return data


def materialize(repo):
    history = chain(repo)
    rows = [r for y in SOURCES for r in plan(repo,history,y)]
    for row in rows:
        row["sha256"] = sha256(contents(repo,row["blob"])).hexdigest()
    return rows


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def cell(value):
    return math.floor(value/.001 + .5 + 1e-9)


def parse(data,year,partial=False):
    if partial:
        data = data[:data.rfind(b"\n")+1]
        if sha256(data).hexdigest() != PREFIX:
            raise ValueError("Wrong partial file")
    footer = re.search(br"### Number of rows returned:\s*(\d+)\s*$",data)
    lines = [s for s in data.splitlines() if s.strip() and not s.startswith(b"#")]
    if not partial and (not footer or int(footer[1]) != len(lines)):
        raise ValueError("Bad footer")
    ids,targets = set(),{}
    for line in lines:
        fields = line.decode().split()
        if len(fields) != 13 or not fields[10].isdigit() or fields[10] in ids:
            raise ValueError("Bad report or ID")
        eid = fields[10]
        ids.add(eid)
        if fields[2:4] != ["eq","l"]:
            continue
        mag,lat,lon = (float(fields[i]) for i in (4,6,7))
        if not (mag >= 2 and math.floor(mag/.1+.5)*.1 >= 3
                and 32 <= lat <= 37 and -122 <= lon <= -114):
            continue
        t = datetime.fromisoformat(fields[0].replace("/","-")+"T"+fields[1])
        if t.year != year:
            raise ValueError("Origin year")
        t = t.replace(microsecond=0)+timedelta(milliseconds=round(t.microsecond/1000))
        targets[eid] = (t.date().isoformat(),cell(lat),cell(lon))
    return ids,targets


def earlier_ids(repo,year):
    with (ROOT/"forecast_v54/releases.csv").open() as f:
        rows = {int(r["issue"][:4]):r for r in csv.DictReader(f)}
    ids = set()
    for y in range(2020,year):
        r = rows[y]
        blob = git(repo,"rev-parse",r["revision"]+f":SCEC_DC/{y}.catalog").decode().strip()
        data = contents(repo,blob)
        if sha256(data).hexdigest() != r["revision_sha256"]:
            raise ValueError("Changed annual input")
        ids.update(parse(data,y)[0])
    return ids


def reconstruct(repo,output):
    path = HERE/"verification.csv"
    if sha256(path.read_bytes()).hexdigest() != "fd744318eb9b0cc6b903871b87cdd3a643f64ef9d09132b995d21eb935bf51c0":
        raise ValueError("Changed deadline manifest")
    with path.open() as f:
        manifest = list(csv.DictReader(f))
    if materialize(repo) != manifest:
        raise ValueError("Wrong verification sources")
    history = chain(repo)
    counts,turnover = [],[]
    for year in SOURCES:
        prior = earlier_ids(repo,year)
        schedule = inputs(year)
        labels = {k:{} for k in DEADLINES}
        daily = {r["issue"]:{k:set() for k in DEADLINES} for r in schedule}
        for r in manifest:
            if not r["week"].startswith(str(year)):
                continue
            _,events = parse(contents(repo,r["blob"]),year)
            end = (datetime.fromisoformat(r["week"])+7*DAY).date().isoformat()
            k = r["deadline"]
            for eid,report in events.items():
                day = report[0]
                if r["week"] <= day < end:
                    if eid in labels[k]:
                        raise ValueError("Repeated target across weeks")
                    labels[k][eid] = report
                    daily[day][k].add(eid)
        for i,r in enumerate(schedule):
            day = r["issue"]
            cutoff = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
            t,sha,tree = choose(history,cutoff)
            if sha != r["commit"] or t != datetime.fromisoformat(r["utc"]):
                raise ValueError("Input release mismatch")
            blob = git(repo,"rev-parse",f"{tree}:SCEC_DC/{year}.catalog").decode().strip()
            data = contents(repo,blob)
            if sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("Wrong issue file")
            current,_ = parse(data,year,sha==PARTIAL)
            if i%7 == 0:
                frozen = current
            for ids in daily[day].values():
                if ids.intersection(current) or ids.intersection(frozen) or ids.intersection(prior):
                    raise ValueError("Previous target ID")
            counts.append(dict(issue=day,**{k:len(v) for k,v in daily[day].items()}))
        for key in ("d1","d28"):
            a,b = labels[key],labels["annual"]
            shared = a.keys() & b.keys()
            turnover.append(dict(year=year,deadline=key,only_early=len(a)-len(shared),
                                 only_annual=len(b)-len(shared),shared=len(shared),
                                 day_changed=sum(a[e][0]!=b[e][0] for e in shared),
                                 cell_changed=sum(a[e][1:]!=b[e][1:] for e in shared)))
    save(output/"counts.csv",counts)
    save(output/"turnover.csv",turnover)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    reconstruct(args.repository,args.output)
