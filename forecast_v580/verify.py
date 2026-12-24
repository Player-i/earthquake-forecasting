"""Independent offline verification of the frozen V5.80 aggregate ledger.

No network; use the authenticated external cache. Decimal summation and
direct spatial/magnitude interval membership, not the primary model parser.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D
from hashlib import sha1, sha256
from pathlib import Path
import json
import math
import random
import sys
import xml.etree.ElementTree as ET

F = D("0.95")
NS = "{http://www.scec.org/xml-ns/csep/forecast/0.1}"


def demand(ok, description):
    if not ok:
        raise ValueError(description)


def close(a, b):
    demand(math.isclose(float(a), float(b), rel_tol=1e-11,
                        abs_tol=1e-10), f"aggregate mismatch: {a} vs {b}")


def raw_check(cache, ledger):
    for name, meta in ledger["inputs"].items():
        data = (cache / name).read_bytes()
        demand(len(data) == meta["bytes"], "size")
        demand(sha256(data).hexdigest() == meta["sha256"], "SHA256")
        demand(sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
               == meta["git_blob_sha1"], "Git blob")


def parse_cells(path, rates):
    out = {}
    for _, cell in ET.iterparse(path, events=("end",)):
        if cell.tag != NS + "cell":
            continue
        corner = (D(cell.attrib["lon"])-D(".05"),
                  D(cell.attrib["lat"])-D(".05"))
        demand(corner not in out, "duplicate cell")
        if rates:
            bins = {D(b.attrib["m"]): D(b.text) for b in cell
                    if b.tag == NS+"bin"}
            demand(set(bins) == {D(i)/10 for i in range(50,91)},
                   "magnitude bins")
            demand(all(x.is_finite() and x >= 0 for x in bins.values()),
                   "rates")
            out[corner] = bins
        else:
            out[corner] = None
        cell.clear()
    demand(len(out) == 8993, "cell count")
    return out


def locate(x, y, grid):
    # Deliberately test actual interval membership rather than rounding.
    matches = [(lo, la) for lo, la in grid if
               lo <= x < lo+D(".1") and la <= y < la+D(".1")]
    demand(len(matches) == 1, "spatial assignment")
    return matches[0]


def log_gain(n, exposure):
    return n * math.log(float(F)) + float((1-F)*exposure)


def percentile(values, p):
    values = sorted(values)
    q = p * (len(values)-1)
    a, b = math.floor(q), math.ceil(q)
    return values[a] + (values[b]-values[a]) * (q-a)


def bootstrap(blocks, time=False):
    rng = random.Random(580)
    ratios, by_year = [], []
    zeros = 0
    for _ in range(10000):
        # Sufficient statistics of sampled blocks, not resampled scores.
        draw = [blocks[rng.randrange(len(blocks))] for _ in blocks]
        n = sum(t[0] for t in draw)
        d = log_gain(n, sum(t[1] for t in draw))
        if n:
            ratios.append(math.exp(d/n))
        else:
            zeros += 1
        if time:
            by_year.append(math.exp(d/10))
    bounds = lambda a: [percentile(a, p) for p in (.025,.975)]
    return bounds(ratios), bounds(by_year) if time else None, zeros


def main(cache, source):
    ledger = json.loads(source.read_text())
    demand(ledger["status"] == "completed", "not a scored run")
    raw_check(cache, ledger)
    result = ledger["result"]
    grid = parse_cells(cache/"forecast.xml", True)
    mask = parse_cells(cache/"mask.xml", False)
    demand(grid.keys() == mask.keys(), "mask")
    exposure_by_region = defaultdict(D)
    region = lambda k: (math.floor(k[0]/2), math.floor(k[1]/2))
    for corner, bins in grid.items():
        exposure_by_region[region(corner)] += sum(bins.values())
    exposure = sum(exposure_by_region.values())
    events = json.loads((cache/"catalog.json").read_text(), parse_float=D)["catalog"]
    counts = Counter()
    ids = set()
    for event_id, t, lat, lon, depth, mag in events:
        y = datetime.fromtimestamp(t/1000, timezone.utc).year
        demand(event_id not in ids and 2010 <= y < 2020
               and 0 <= depth < 30 and mag >= D("4.95"), "target filter")
        ids.add(event_id)
        corner = locate(lon, lat, grid)
        mags = [m for m in grid[corner] if m-D(".05") <= mag
                and (m == 9 or mag < m+D(".05"))]
        demand(len(mags) == 1, "magnitude assignment")
        counts[(y, corner, mags[0])] += 1
    n = len(events)
    close(n, result["report_count"])
    close(exposure, result["expected_baseline"])
    close(exposure*F, result["expected_candidate"])
    delta = log_gain(n, exposure)
    close(delta, result["delta_nats"])
    close(math.exp(delta/n), result["gain_per_report"])
    close(math.exp(delta/10), result["gain_per_year"])
    # Independent count and annual space–magnitude Poisson scores.
    for q, suffix in ((D(1), "baseline"), (F, "candidate")):
        lam = float(exposure*q)
        close(n*math.log(lam)-lam-math.lgamma(n+1),
              result["count_ll_"+suffix])
        terms = []
        for (year, corner, m), count in counts.items():
            rate = float(grid[corner][m]*q/10)
            demand(rate > 0, "joint support")
            terms.append(count*math.log(rate)-math.lgamma(count+1))
        close(math.fsum(terms)-lam, result["joint_ll_"+suffix])
    by_year = Counter()
    by_region = Counter()
    for (year, corner, m), count in counts.items():
        by_year[year] += count
        by_region[region(corner)] += count
    temporal = [(by_year[y]+by_year[y+1], exposure/5)
                for y in range(2010,2020,2)]
    spatial = [(by_region[k], exposure_by_region[k])
               for k in sorted(exposure_by_region)]
    close(len(spatial), result["geo_blocks"])
    p, py, z = bootstrap(temporal, True)
    g, _, gz = bootstrap(spatial)
    for actual, expected in zip(p+py+g, result["paired_95_per_report"]
                                +result["paired_95_per_year"]
                                +result["geo_paired_95_per_report"]):
        close(actual, expected)
    demand(z == result["zero_report_bootstrap_draws"] and
           gz == result["geo_zero_report_draws"], "zero draw counts")
    close(sum(log_gain(by_year[y], exposure/10) for y in range(2010,2020)
              if by_year[y]), result["active_year_delta_nats"])
    close(sum(log_gain(0, exposure/10) for y in range(2010,2020)
              if not by_year[y]), result["quiet_year_delta_nats"])
    print("V5.80: independent hashes, mask, target assignment, integrated scores,"
          " and paired temporal/spatial intervals reproduced")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
