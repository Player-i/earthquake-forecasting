"""Independent checks of report membership, IDs, clocks and 30-day counts.

Run with QUAKE_WORKDIR pointing to the original split workspace and QUAKE_ROOT
to the experiment root (defaults to the current directory). Pinned release files
are read under QUAKE_WORKDIR/.cache/forecast_v4/npp_bench/repo, or NPP_REPO.
No project modules, fitted objects, intensities or log scores are used.
Outputs are written beside this script only, after every check passes.
"""
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import shapely

PIN = "26d18048e1ca8ff2b02c7016b993de48ed0760f5"
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["QUAKE_WORKDIR"]).resolve()
BASE = Path(os.environ.get("QUAKE_ROOT", ".")).resolve()
REPO = Path(os.environ.get("NPP_REPO", WORK / ".cache/forecast_v4/npp_bench/repo")).resolve()
ETAS = REPO / "Experiments/ETAS"
DAY = 86_400_000
FIELDS = ["eid", "t", "la", "lo", "m"]
CONFIGS = ("ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30",
           "SaltonSea_10", "SanJac_10", "WHITE_06")


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def source_files():
    files = set()
    for line in (HERE / "pinned.sha256").read_text().splitlines():
        sha, name = line.split()
        path = (REPO / name).resolve()
        check(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"Changed source {name}")
        files.add(path)
    return files


def release_clocks(notes, config):
    pairs = re.findall(r"^(\w+) = pd.Timestamp\('([^']+)'\)", notes, flags=re.M)
    table = {k: pd.Timestamp(v, tz="UTC") for k, v in pairs}
    names = ["auxiliary_start", "training_start", "validation_start", "testing_start", "testing_end"]
    times = [table[k] for k in names]
    fields = ["auxiliary_start", "timewindow_start", "timewindow_end", "testwindow_end"]
    check([pd.Timestamp(config[k], tz="UTC") for k in fields] == times[:2] + times[3:],
          "Config and published calendars differ")
    check(all(t == t.normalize() for t in times) and times == sorted(set(times)),
          "Unexpected calendar")
    return times


def recover(xy):
    """Follow the documented seed-42 draws on this prefix, in file order.

    Most original coordinates use at most seven decimal places. Only consume a
    draw if its inverse is on the grid. A few original ComCat reports carry
    extra precision. Preserve those values without consuming a draw.
    """
    xy = xy.copy()
    flagged = (abs(xy - xy.round(7)) > 1e-12).any(axis=1)
    draws = np.random.RandomState(42).uniform(-0.0025, 0.0025, (flagged.sum(), 2))
    used = np.zeros(len(xy), bool)
    n = 0
    for i in np.flatnonzero(flagged):
        orig = xy[i] - draws[n]
        if (abs(orig - orig.round(7)) <= 1e-12).all():
            xy[i] = orig.round(7)
            used[i] = True
            n += 1
    return xy, used


def read_release(config, cat, checked):
    rawfile = (ETAS / config["fn_catalog"]).resolve()
    polygon = (ETAS / config["shape_coords"]).resolve()
    notes = rawfile.with_name("README.md")
    check({rawfile, polygon, notes} <= checked, f"{cat} source absent from pin list")
    text = notes.read_text()
    clocks = release_clocks(text, config)
    aux, train, val, test, end = clocks
    vertices = np.load(polygon, allow_pickle=False)
    poly = shapely.Polygon(vertices[:, ::-1])  # files store latitude first
    check(poly.is_valid, f"{cat} invalid polygon")
    d = pd.read_csv(rawfile, index_col=0, float_precision="round_trip")
    check(d.index.is_unique and d.index.dtype.kind in "iu", f"{cat} IDs")
    raw = pd.to_datetime(d.time, utc=True, format="mixed")
    t = raw.dt.round("ms")
    check(t.is_monotonic_increasing, f"{cat} chronology")
    for cut in clocks:
        check(raw.lt(cut).equals(t.lt(cut)), f"{cat} clock rounding crosses {cut}")
    xy = d[["longitude", "latitude"]].to_numpy()
    full, used = recover(xy)
    # Independent confirmation using duplicate locations and counts documented
    # by EarthquakeNPP. This full-file comparison is an audit only.
    np.testing.assert_array_equal(used, pd.DataFrame(full).duplicated(keep=False))
    counts = re.findall(r"there are (\d+) duplicate points,", text)
    check(used.sum() == int(counts[int(cat.startswith("SaltonSea"))]), f"{cat} jitter count")
    for cut in (val, test):
        prefix = t.lt(cut).to_numpy()
        restored, _ = recover(xy[prefix])
        np.testing.assert_array_equal(restored, full[prefix])
    # Native Datasets/*/README.md uses intersects, which includes boundaries.
    native = shapely.intersects_xy(poly, *xy.T)
    inside = shapely.intersects_xy(poly, *full.T)
    check(config["delta_m"] == 0.1, f"{cat} reporting step")
    mag = np.floor(d.magnitude.to_numpy() / 0.1 + 0.5) * 0.1
    z = pd.DataFrame(dict(eid=d.index.to_numpy(), utc=t.to_numpy(),
                          t=((t - aux) / pd.Timedelta(days=1)).to_numpy(),
                          m=mag, lo=full[:, 0], la=full[:, 1], native=native,
                          inside=inside, jitter_lon=xy[:, 0], jitter_lat=xy[:, 1]))
    return z[z.m >= config["mc"]], clocks, vertices


def compare_events(got, expected, label):
    check(got.eid.is_unique and got.eid.dtype.kind in "iu", f"{label} IDs")
    check(got.t.is_monotonic_increasing, f"{label} chronology")
    a = got.sort_values("eid")
    b = expected.sort_values("eid")
    np.testing.assert_array_equal(a.eid, b.eid, err_msg=label)
    np.testing.assert_array_equal(a[["la", "lo", "m"]], b[["la", "lo", "m"]], err_msg=label)
    # Compare complete integer-millisecond clocks, allowing only sub-microsecond
    # float serialization differences at offsets of thousands of days.
    np.testing.assert_allclose(a.t.to_numpy() * DAY, np.rint(b.t.to_numpy() * DAY),
                               rtol=0, atol=0.001, err_msg=label)


def fingerprint(d):
    """Hash ordered pairs of event ID and absolute UTC milliseconds."""
    digest = hashlib.sha256()
    for row in d.sort_values(["utc", "eid"]).itertuples():
        digest.update(f"{row.eid},{row.utc.value // 1_000_000}\n".encode("ascii"))
    return digest.hexdigest()


def ledgers(cat, cut, period, events, left, right, aux):
    stage = "dev" if period == "val" else "evaluation"
    key = f"{cat}_{round(10*cut)}_{period}"
    base = BASE / "results/seven" / stage / "ledgers"
    tags = ["catalog", "period", "cut", "target", "block"]
    reports = pd.read_csv(base / f"{key}_targets.csv", usecols=tags+FIELDS,
                          float_precision="round_trip")
    blocks = pd.read_csv(base / f"{key}_blocks.csv", usecols=tags+["model", "start", "end", "n"])
    for table in (reports, blocks):
        check(((table.catalog == cat) & (table.period == period) & (table.cut == cut) &
               table.target.isin([3, 4])).all(), f"{key} wrong tags")
    a, b = (left - aux).days, (right - aux).days
    starts = np.arange(a, b, 30)
    ends = np.minimum(starts + 30, b)
    for m in (3, 4):
        wanted = events[events.m >= m]
        subset = reports[reports.target == m]
        compare_events(subset, wanted, f"{key} M{m}")
        block = ((wanted.utc - left) // pd.Timedelta(days=30)).to_numpy(dtype=int)
        np.testing.assert_array_equal(subset.block, block, err_msg=key)
        counts = np.bincount(block, minlength=len(starts))
        rows = blocks[blocks.target == m]
        check(set(rows.model) == {"etas", "calibrated", "v3"}, f"{key} models")
        for _, group in rows.groupby("model"):
            np.testing.assert_array_equal(group.sort_values("block")[["block", "start", "end", "n"]],
                                          np.column_stack([np.arange(len(starts)), starts, ends, counts]),
                                          err_msg=f"{key} M{m} block counts")
    return key


def main():
    checked = source_files()
    summary, changes, ledgers_seen, common = [], [], [], {}
    for cat in CONFIGS:
        filename = ETAS / "config" / f"{cat}.json"
        check(filename in checked, f"{cat} config pin")
        config = json.loads(filename.read_text())
        mc = config["mc"]
        check(round(10*mc) == int(cat.split("_")[-1]), f"{cat} history threshold")
        d, clocks, vertices = read_release(config, cat, checked)
        aux, train, val, test, end = clocks
        dev = WORK / "seven/development" / cat
        check(json.loads((dev / "config.json").read_text()) == config, f"{cat} split config")
        np.testing.assert_array_equal(np.load(dev / "polygon.npy", allow_pickle=False), vertices)
        seen = set()
        for split, left, right in [("development", aux, test), ("held", test, end)]:
            source = d[(d.utc >= left) & (d.utc < right) & d.inside]
            part = pd.read_csv(WORK / "seven" / split / cat / "events.csv", float_precision="round_trip")
            compare_events(part, source, f"{cat} {split}")
            check(seen.isdisjoint(part.eid), f"{cat} split overlap")
            seen.update(part.eid)
            check(part.t.between((left-aux).days, (right-aux).days, inclusive="left").all(),
                  f"{cat} {split} leakage")
        for period, left, right in zip(("aux", "train", "val", "test"), clocks, clocks[1:]):
            window = d[(d.utc >= left) & (d.utc < right)]
            selected = window[window.inside]
            native = window[window.native]
            delta = window[window.inside != window.native]
            for row in delta.itertuples():
                changes.append(dict(catalog=cat, period=period, eid=row.eid, utc=row.utc.isoformat(),
                                    m=round(row.m, 1), restored_inside=row.inside, native_inside=row.native,
                                    lat=row.la, lon=row.lo, native_lat=row.jitter_lat, native_lon=row.jitter_lon))
            line = dict(catalog=cat, history_cut=mc, period=period, start_utc=left.date(),
                        end_exclusive_utc=right.date(), reports=len(selected), native_reports=len(native),
                        changed_membership=len(delta))
            for m in (3, 4):
                targets = selected[selected.m >= m]
                old = native[native.m >= m]
                key = (config["fn_catalog"], period, m)
                stamp = fingerprint(targets)
                check(common.setdefault(key, stamp) == stamp, f"{cat} inconsistent shared targets")
                line.update({f"m{m}": len(targets), f"native_m{m}": len(old),
                             f"m{m}_changed_ids": len(set(old.eid) ^ set(targets.eid)),
                             f"m{m}_id_utc_sha256": stamp})
            summary.append(line)
            if period in ("val", "test"):
                cuts = [mc] if cat.startswith("SCEDC") else [mc, 3.0]
                for cut in cuts:
                    ledgers_seen.append(ledgers(cat, cut, period, selected, left, right, aux))
    check(len(set(ledgers_seen)) == 22, "Missing ledger pairs")
    pd.DataFrame(summary).to_csv(HERE / "split_summary.csv", index=False)
    pd.DataFrame(changes).to_csv(HERE / "polygon_changes.csv", index=False)
    print(f"Passed {len(CONFIGS)} configurations and {len(ledgers_seen)} target/block ledger pairs at {PIN}.")


if __name__ == "__main__":
    main()
