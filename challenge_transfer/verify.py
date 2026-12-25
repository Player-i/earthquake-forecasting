"""Audit GeoNet counts, correction histories, log scores and point gains without model imports."""
import argparse
import csv
import json
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from math import exp, fsum, isclose, isfinite, log
from pathlib import Path

from . import geonet

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results/challenge_transfer"
BASES = ("regional", "adaptive")
RIVALS = ("regional", "regional_online", "adaptive", "adaptive_online")
STREAMS = ("v510", "repeat")


def counts():
    """Assign each preferred origin to the half-open UTC periods."""
    start = datetime(2016, 1, 1, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bins = [0] * (((end-start).days + 29)//30)
    for row in csv.DictReader(StringIO(geonet.checked().decode())):
        t = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
        if start <= t < end:
            bins[(t-start).days//30] += 1
    return bins


def check(actual, expected, field):
    if not isclose(float(actual), expected, rel_tol=0, abs_tol=2e-9):
        raise ValueError(f"Mismatch in {field} ({actual} vs {expected})")


def audit(blocks, summary):
    events = counts()
    if len(blocks) != len(events) or sum(events) != 2414:
        raise ValueError("Incomplete test period")
    sums = {k: 0. for k in (*BASES, *STREAMS)}
    n = 0
    for i, row in enumerate(blocks):
        if row["dataset"] != "GeoNet_40":
            raise ValueError("Wrong geographic panel")
        b = {k: float(v) for k, v in row.items() if k != "dataset"}
        if not all(map(isfinite, b.values())):
            raise ValueError("Non-finite ledger entry")
        check(b["start"], 5844 + 30*i, "start")
        check(b["end"], min(5844 + 30*(i+1), 9497), "end")
        check(b["events"], events[i], "events")
        check(b["previous_n"], events[i-1] if i else 0, "previous_n")
        for k in sums:
            if k in STREAMS:
                value = b[k+"_previous_mass"]
                if (i == 0 and value != 0) or (i > 0 and value <= 0):
                    raise ValueError("Invalid closed-period calibration mass")
                sums[k] += value
            scale = min(1.5, max(.6, (200+n)/(200+sums[k])))
            check(b[k+"_scale"], scale, k+"_scale")
            gain = events[i]*log(scale)
            if k in BASES:
                mass = b[k+"_exposure"]
                if mass <= 0:
                    raise ValueError("Invalid regional exposure")
                sums[k] += mass
                check(b[k], b[k+"_reward"]-mass, k)
                check(b[k+"_online"], b[k+"_reward"]+gain-scale*mass, k+"_online")
            else:
                charge = b["regional_exposure"] + scale*b["control_v54"] - b["control_mass"]
                check(b[k+"_charge"], charge, k+"_charge")
                check(b[k], b["regional_reward"]+b["log_factor"]+gain-charge, k)
        n += events[i]
    total = {k: fsum(float(row[k]) for row in blocks) for k in (*STREAMS, *RIVALS)}
    best = max(RIVALS, key=total.get)
    if [r["reference"] for r in summary] != [*RIVALS, "best_of_four"]:
        raise ValueError("Missing reference")
    for row in summary:
        if row["best_rival"] != best:
            raise ValueError("Inconsistent best rival")
        name = row["reference"]
        ll = total[best if name == "best_of_four" else name]
        check(row["events"], n, "events")
        check(row["rival_ll"], ll, "rival_ll")
        check(row["v510_ll"], total["v510"], "v510_ll")
        for key, field in zip(STREAMS, ("gain", "repeat_gain")):
            check(row[field], exp((total[key]-ll)/n), field)
    return best, exp((total["v510"]-total[best])/n)


def verify(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    if meta["raw_sha256"] != geonet.RAW or meta["extract_sha256"] != geonet.SHA:
        raise ValueError("Unexpected snapshot")
    for root, group in ((ROOT, "sources"), (folder, "outputs")):
        for file, digest in meta[group].items():
            if sha256((root/file).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum changed for {file}")

    def rows(name):
        with (folder/name).open(newline="") as f:
            return list(csv.DictReader(f))

    return audit(rows("blocks.csv"), rows("summary.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RESULTS)
    best, ratio = verify(parser.parse_args().folder)
    print(f"Reconstructed 122 blocks and 2,414 reports. V5.10 vs {best} = {ratio:.8f}x")
