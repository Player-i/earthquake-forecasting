"""Offline weekly research forecasts from issue-time observations only.

Supply the issues.csv schema without split. Optional --earlier rows use
the earlier.csv schema. Their nominal clocks cannot establish public release.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .earlier import DAY, MAIN, REGION, TIMES, overlap
from .search import HERE, OUT, digest, predict, validate

COUNTS = "n3 n4 n5 n6 n7".split()
CLOCK = "ms_time cat_end t0 t1 update creation_time index_time".split()
CIRCLE = "reg_lat reg_lon radius min_depth max_depth min_mag".split()
ISSUE = (["id"] + COUNTS + "age start mag mcat lat lon depth".split() + CIRCLE +
         "cat_count cat_maxmag lead mag_comp_regime generic_regime".split() + CLOCK)
PRIOR = ["prior_" + key for key in ("vid n3 n4 count age match overlap".split() + TIMES + MAIN + REGION)]
EARLIER = ("id selected_vid selected_t0 selected_cutoff prior_available prior_index_verified".split()
           + PRIOR)
TEXT = {"id", "mag_comp_regime", "generic_regime", "selected_vid", "prior_vid", "prior_ms_id"}


def read(path, fields):
    raw = path.read_bytes()
    x = pd.read_csv(BytesIO(raw), float_precision="round_trip",
                    dtype={c: str if c in TEXT else float for c in fields})
    if (set(x) != set(fields) or not x.index.equals(pd.RangeIndex(len(x)))
            or not x.id.is_unique or x.id.fillna("").str.strip().eq("").any()):
        raise ValueError(f"Invalid columns or duplicate/missing id in {path}")
    return x, sha256(raw).hexdigest()


def valid_numbers(x, fields, integers):
    numbers = x[[k for k in fields if k not in TEXT]]
    return (np.isfinite(numbers).all().all() and (x[integers] % 1 == 0).all().all()
            and (x[integers] >= 0).all().all())


def issues(path):
    x, checksum = read(path, ISSUE)
    ints = CLOCK + COUNTS + ["cat_count"]
    if (x.empty or x.isna().any().any() or not valid_numbers(x, ISSUE, ints)
            or (np.diff(x[COUNTS], axis=1) > 0).any()):
        raise ValueError("Expected complete issues with nested integer M3–7 counts")
    ok = ((x.ms_time < x.cat_end) & (x.cat_end <= x.creation_time)
          & (x.creation_time <= x["update"]) & (x["update"] <= x.index_time)
          & (x.index_time < x.t0) & (x.t1 == x.t0 + 7 * DAY)
          & (x.creation_time - x.ms_time).between(DAY, 7 * DAY)
          & (x.radius > 0) & (x.min_depth == -5) & (x.max_depth == 700)
          & x.lat.between(-90, 90) & x.reg_lat.between(-90, 90))
    derived = [(x.cat_end - x.ms_time) / DAY, (x.t0 - x.ms_time) / DAY,
               (x.t0 - x["update"]) / 1000]
    if not ok.all() or not np.allclose(x[["age", "start", "lead"]], np.array(derived).T,
                                      rtol=0, atol=1e-10):
        raise ValueError("Invalid weekly issue chronology, region or derived times")
    x[ints] = x[ints].astype("int64")
    return x, checksum


def with_prior(x, path):
    checksum = ""
    if path is None:
        p = pd.DataFrame(columns=EARLIER, dtype=float)
    else:
        p, checksum = read(path, EARLIER)
        if not p.id.isin(x.id).all() or not p.prior_available.isin([0, 1]).all():
            raise ValueError("Unknown earlier issue or invalid availability")
    z = x.merge(p, how="left", on="id", validate="one_to_one")
    supplied = z.prior_available.notna()
    matched = ((z.selected_vid == z.id + "/" + z["update"].astype(str))
               & (z.selected_t0 == z.t0) & (z.selected_cutoff == z.cat_end))
    if not matched[supplied].all():
        raise ValueError("Earlier observations do not match selected version")
    active = z.prior_available == 1
    a = z.loc[active]
    clocks = ["prior_" + k for k in TIMES]
    ints = clocks + ["prior_ms_time", "prior_n3", "prior_n4", "prior_count"]
    if not a.empty:
        if (a[PRIOR].isna().any().any() or not valid_numbers(a, PRIOR, ints)
                or (a.prior_reg_radius <= 0).any()):
            raise ValueError("Incomplete earlier observations")
        ages = a[clocks].sub(a.prior_ms_time, axis=0) / DAY
        prior_circle = ["prior_" + k for k in REGION[:3]]
        area = [overlap(*u, *v) for u, v in zip(a[prior_circle].values, a[CIRCLE[:3]].values)]
        valid = ((a.prior_vid == a.id + "/" + a.prior_update_time.astype("int64").astype(str))
                 & (a.prior_ms_id == a.id) & (a.prior_cat_end <= a.prior_creation_time)
                 & (a.prior_creation_time <= a.prior_update_time) & (a.prior_update_time < a.cat_end)
                 & (ages >= .5).all(axis=1) & (ages <= 1.1).all(axis=1)
                 & np.isclose(a.prior_age, ages.prior_cat_end, rtol=0, atol=1e-10)
                 & (a.prior_n3 >= a.prior_n4) & a.prior_match.isin([0, 1])
                 & np.isclose(a.prior_overlap, area, rtol=0, atol=1e-10))
        if not valid.all():
            raise ValueError("Invalid earlier version, clocks or observations")
    z.loc[~active, PRIOR + ["prior_index_verified"]] = np.nan
    z.loc[~active, ["prior_match", "prior_available"]] = 0
    return z, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Use positive --workers and a new output path")
    x, checksum = issues(args.input)
    x, earlier_checksum = with_prior(x, args.earlier)
    raw = (OUT / "lock.json").read_bytes()
    lock = json.loads(raw)
    expected = {k: v for k, v in lock["hashes"].items() if k.startswith("oaf/") and k.endswith(".py")}
    if expected != {"oaf/" + f.name: digest(f) for f in HERE.glob("*.py")}:
        raise ValueError("Missing, unlocked or changed oaf code")
    weights = lock["weights"]
    if len(weights) != lock["rounds"] or not all(0 <= w <= 1 for w in weights):
        raise ValueError("Invalid lock weights")

    from .transfer import run
    base = run(x[ISSUE], workers=min(args.workers, len(x)))
    p = predict(x.merge(base, on="id", validate="one_to_one"), weights)
    validate(p, len(x))
    out = x[["id"] + CLOCK + CIRCLE + ["prior_available"]].copy()
    out[["p3", "p4"]] = p
    out["input_sha256"] = checksum
    out["earlier_sha256"] = earlier_checksum
    out["lock_sha256"] = sha256(raw).hexdigest()
    out.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
