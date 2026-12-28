"""Source-authenticated GEAR1 geometry-only diagnostic; no rate or catalog interpretation."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

from forecast_v5104 import acquire
from forecast_v596.acquire import external, need

SOURCE_SHA = "5d0030a611f513c78edb57ca27fd936e97ca8e6addcdbdf2242e1eea9a2c792c"
D = Decimal
U = D(1_000_000)


def number(raw):
    try:
        v = D(raw)
    except InvalidOperation:
        raise ValueError("invalid geometry number") from None
    need(v.is_finite(), "nonfinite geometry number")
    return v


def decimal_text(value):
    return format(value.normalize(), "f") if value else "0"


def interval_counts(counter, names=("lower", "upper")):
    return [{names[0]: decimal_text(a), names[1]: decimal_text(b), "rows": n}
            for (a, b), n in sorted(counter.items())]


def numeric_counts(counter):
    return [{"value": decimal_text(v), "rows": n} for v, n in sorted(counter.items())]


def histogram(values):
    return {str(k): v for k, v in sorted(Counter(values).items())}


def geometry(lines):
    """Inspect geometry columns 0..7, mask flag 9; arbitrary token 8 is ignored."""
    depths, mags = Counter(), Counter()
    xwidths, ywidths, flags = Counter(), Counter(), Counter()
    raw_spatial, canonical_spatial = set(), set()
    bycell = defaultdict(Counter)
    cellflags, celldepths, cellmags = defaultdict(set), defaultdict(set), defaultdict(set)
    full, active = set(), set()
    minima, maxima = [None]*8, [None]*8
    duplicates = invalid_bounds = crossing = nonpositive = off_micro = 0
    rows = 0

    for line in lines:
        tok = line.split()
        if not tok:
            continue
        need(len(tok) == 10, "expected ten-column CSEP schema")
        # Intentionally do not parse, validate, store, hash individually or output tok[8].
        vals = tuple(number(t) for t in tok[:8])
        lon0, lon1, lat0, lat1, z0, z1, m0, m1 = vals
        flag = number(tok[9])
        rows += 1
        flags[flag] += 1
        for i, v in enumerate(vals):
            minima[i] = v if minima[i] is None else min(minima[i], v)
            maxima[i] = v if maxima[i] is None else max(maxima[i], v)
        off_micro += int(any((v*U) != (v*U).to_integral_value() for v in vals))
        dx, dy = lon1-lon0, lat1-lat0
        xwidths[dx] += 1
        ywidths[dy] += 1
        depths[(z0,z1)] += 1
        mags[(m0,m1)] += 1
        nonpositive += int(dx <= 0 or dy <= 0 or z1 <= z0 or m1 <= m0)
        invalid_bounds += int(not (-180 <= lon0 < 360 and -90 <= lat0 < lat1 <= 90))
        x = (lon0+D(180)) % D(360) - D(180)
        # Decimal remainder is signed; repair negative residues before canonicalization.
        if x < -180:
            x += 360
        crossing += int(x+dx > 180 or x+dx <= x)
        rawcell = (lon0,lon1,lat0,lat1)
        cell = (x,x+dx,lat0,lat1)
        raw_spatial.add(rawcell)
        canonical_spatial.add(cell)
        key = (*cell,z0,z1,m0,m1)
        duplicates += int(key in full)
        full.add(key)
        if flag == 1:
            active.add(key)
        cellflags[cell].add(flag)
        celldepths[cell].add((z0,z1))
        cellmags[cell].add((m0,m1))
        bycell[cell][(z0,z1,m0,m1)] += 1

    need(rows > 0, "empty source geometry")
    terminal = max(m[0] for m in mags)
    depth_mag_pairs = set((z0,z1,m0,m1) for z0,z1 in depths for m0,m1 in mags)
    observed_depth_mag_pairs = set(k[-4:] for k in full)
    # Assess coverage against actual global pair set, not a presumed physical depth range.
    n_complete = sum(set(bins) == observed_depth_mag_pairs for bins in bycell.values())
    x_alignment = y_alignment = None
    widths = set(xwidths) | set(ywidths)
    uniform = len(widths) == 1 and next(iter(widths)) > 0
    if uniform:
        w = next(iter(widths))
        xa = min(cell[0] for cell in canonical_spatial)
        ya = min(cell[2] for cell in canonical_spatial)
        x_alignment = sum((cell[0]-xa)%w != 0 for cell in canonical_spatial)
        y_alignment = sum((cell[2]-ya)%w != 0 for cell in canonical_spatial)
        divides_world = (D(360)%w==0 and D(180)%w==0)
    else:
        divides_world = None
    mask_hist = {
        "all_active": sum(f == {D(1)} for f in cellflags.values()),
        "all_inactive": sum(f == {D(0)} for f in cellflags.values()),
        "mixed_or_invalid": sum(f not in ({D(0)}, {D(1)}) for f in cellflags.values()),
    }
    range_names = ("lon_lower","lon_upper","lat_lower","lat_upper","depth_lower","depth_upper","mag_lower","mag_upper")
    return {
        "rows": rows,
        "depth_intervals": interval_counts(depths),
        "magnitude_intervals": interval_counts(mags),
        "terminal_magnitude_edges": interval_counts(Counter({m:n for m,n in mags.items() if m[0]==terminal})),
        "distinct_magnitude_lower_edges": len(set(m[0] for m in mags)),
        "depth_magnitude_pairs": len(observed_depth_mag_pairs),
        "depth_magnitude_cartesian_complete": observed_depth_mag_pairs == depth_mag_pairs,
        "x_widths_degrees": numeric_counts(xwidths),
        "y_widths_degrees": numeric_counts(ywidths),
        "uniform_positive_square_cells": uniform,
        "width_divides_world_axes": divides_world,
        "longitude_alignment_off_cells": x_alignment,
        "latitude_alignment_off_cells": y_alignment,
        "reported_ranges": {k:[decimal_text(a),decimal_text(b)] for k,a,b in zip(range_names,minima,maxima)},
        "off_exact_microdegree_or_micro_unit_rows": off_micro,
        "invalid_spatial_bound_rows": invalid_bounds,
        "canonical_dateline_crossing_rows": crossing,
        "nonpositive_width_or_interval_rows": nonpositive,
        "flag_rows": numeric_counts(flags),
        "source_spatial_cells": len(raw_spatial),
        "canonical_spatial_cells": len(canonical_spatial),
        "canonical_alias_cell_count": len(raw_spatial)-len(canonical_spatial),
        "cell_flags": mask_hist,
        "unique_native_depth_mag_bins": len(full),
        "unique_active_native_depth_mag_bins": len(active),
        "duplicate_canonical_depth_mag_rows": duplicates,
        "pairs_per_spatial_cell_histogram": histogram(len(v) for v in bycell.values()),
        "distinct_depth_intervals_per_cell_histogram": histogram(len(v) for v in celldepths.values()),
        "distinct_magnitude_intervals_per_cell_histogram": histogram(len(v) for v in cellmags.values()),
        "cells_with_all_observed_depth_mag_pairs": n_complete,
        "cells_missing_observed_depth_mag_pairs": len(bycell)-n_complete,
    }


def run(cache, receipt):
    cache = external(cache)
    payload = Path(receipt).read_bytes()
    need(hashlib.sha256(payload).hexdigest() == SOURCE_SHA, "source receipt SHA mismatch")
    r = json.loads(payload)
    need(r["status"]=="acquisition_complete" and not any(r[k] for k in
         ("rate_values_read","calibration_values_read","target_values_read")), "source receipt gate")
    rows = [row for row in r["records"] if row["file"] == acquire.GEAR1_NAME and row["status"]=="ok"]
    need(len(rows)==1, "GEAR1 unique authenticated source record required")
    model = cache / acquire.GEAR1_NAME
    acquire.verify_file(model, rows[0])
    with model.open("r", encoding="ascii") as stream:
        return geometry(stream)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","receipt","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    out=external(a.out)
    need(not out.exists(), "fresh external output required")
    result={"status":"blocked", "stage":"geometry_only", "source_receipt_sha256":SOURCE_SHA,
            "rate_values_interpreted":False, "calibration_payload_read":False,
            "target_payload_read":False, "assessment_score":None}
    try:
        result.update(run(a.cache,a.receipt))
        result["status"]="geometry_diagnostic_complete"
    except Exception as e:
        result.update(error_type=type(e).__name__,error="authenticated geometry diagnostic failed")
    with out.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(result["status"])
    return 0 if result["status"]=="geometry_diagnostic_complete" else 1


if __name__=="__main__":
    raise SystemExit(main())
