"""Materialize daily release metadata from a local SCEDC/SCEDC-catalogs clone."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import re
from tempfile import NamedTemporaryFile

from forecast_v514.verify_releases import REFERENCE as REF25
from forecast_v515.verify_releases import REFERENCE as REF24


def complete(data, sha):
    if sha == "bad4eac2ebeaf4dfd3058881dbc73b386de2bde4":
        if sha256(data).hexdigest() != "ebf0a9e48664a7fb5dcbc2c7ad13e656db5ff4966cc7b79052c4f2e292bbfe3a":
            raise ValueError("Changed partial catalog")
        return
    footer = re.search(br"### Number of rows returned:\s*(\d+)\s*$", data)
    count = sum(bool(s.strip()) and not s.startswith(b"#") for s in data.splitlines())
    if not footer or int(footer[1]) != count:
        raise ValueError(f"Incomplete catalog {sha}")


def collect(year, repo, folder, output):
    start, weeks, ref = {2025: ("2025-02-02", 47, REF25), 2024: ("2024-09-15", 15, REF24)}[year]
    first = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    log = check_output(["git", "-C", repo, "log", "--first-parent", "--format=%H %ct", ref,
                        "-n", "450"], text=True)
    rows = [(s, datetime.fromtimestamp(int(t), timezone.utc)) for s,t in
            (line.split() for line in log.splitlines())]
    if any(a[1] <= b[1] for a,b in zip(rows, rows[1:])):
        raise ValueError("Check release order")
    folder.mkdir(exist_ok=True, parents=True)

    def get(i):
        day = first+timedelta(days=i)
        sha, stamp = next(row for row in rows if row[1] < day)
        if day-stamp > timedelta(hours=36):
            raise ValueError(day)
        file = folder/f"{sha}-{year}.catalog"
        path = f"SCEC_DC/{year}.catalog"
        if not file.exists():
            url = f"https://raw.githubusercontent.com/SCEDC/SCEDC-catalogs/{sha}/{path}"
            raw = check_output(["curl","-fsSL","--retry","3","--max-time","90",url])
            with NamedTemporaryFile(dir=folder,delete=False) as temp:
                temp.write(raw)
            Path(temp.name).replace(file)
        complete(file.read_bytes(),sha)
        blob = check_output(["git","-C",repo,"rev-parse",sha+":"+path],text=True).strip()
        if check_output(["git","hash-object",file],text=True).strip() != blob:
            raise ValueError(file)
        return day.date(), sha, stamp.isoformat().replace("+00:00","Z"), sha256(file.read_bytes()).hexdigest()

    with ThreadPoolExecutor(8) as pool:
        manifest = list(pool.map(get, range(7*weeks)))
    with output.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["issue","commit","utc","sha256"])
        writer.writerows(manifest)


if __name__ == "__main__":
    collect(int(sys.argv[1]), *map(Path,sys.argv[2:]))
