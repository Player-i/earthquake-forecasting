"""Authenticate original releases and score a locked weekly replay."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523 import labels, decoder, replay
from forecast_v523.cohort import DAY
from forecast_v523.replay import check, read_file
from forecast_v526.analyze import pinned
from forecast_v529.model import predictions
from forecast_v531.replay import features
from .cohort import ROOT, DEST, prior, screen
from .model import forecast

SCREEN = "627abf226f40c66c0cce24dba1cc3fac7bbfca344e86c1e64655c2dfdf658e60"


def lock(data, work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest() == SCREEN, "changed screen")
    meta = pd.read_csv(work/"index.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(picks, meta[picks.columns])
    check(not meta.status.eq("unavailable").any(), "retry metadata download")
    meta = meta.drop(columns=["forecast_url", "data_url"])
    versions = source(data)
    for r in meta.itertuples():
        if r.status != "ok":
            continue
        if not r.update_time <= int(r.index_time) < r.t0:
            meta.loc[r.Index, "status"] = "late_index"
            continue
        pair = features(r, versions.loc[r.vid], work/"raw")
        check(pair[0]["lag"] == 10, "wrong lag")
    valid = meta.status == "ok"
    available = labels.counts(data, meta[valid])
    meta.loc[valid & ~meta.vid.isin(available), "status"] = "coverage"
    check(len(available) > 0, "empty sample")
    return meta


def source(data):
    return pd.read_csv(labels.checked(data, "versions_qc.csv.gz"), low_memory=False,
                       float_precision="round_trip").set_index("vid", verify_integrity=True)


def issue(r, v, raw, new):
    a, b = (features if new else replay.features)(r, v, raw)
    folder = raw/str(r.update_time)
    fd = read_file(folder/"forecast_data.json", r.data_sha256)
    f = read_file(folder/"forecast.json", r.forecast_sha256)
    origin = fd["mainshock"]["mainshock_time"]
    history = [x for x in decoder.read(fd, f, r.update_time) if x.time >= origin+3]
    pred = forecast(a["d"], a["s"], a["mcat"],
                    [(x.time-origin)/DAY for x in history], [x.mag for x in history])
    baseline = predictions(pd.DataFrame([a, b]).assign(n3=a["n"], n4=b["n"]))["nested"]
    np.testing.assert_allclose(pred["nested"], baseline, rtol=0, atol=1e-12)
    usgs = np.array([a["p"], b["p"]])
    pred.update(usgs=usgs, half=(usgs+baseline)/2)
    row = {key: a[key] for key in ("vid", "t0", "lat", "lon", "radius")}
    for name, pair in pred.items():
        check(0 <= pair[1] <= pair[0] <= 1, "non-nested probability")
        row[name+"3"], row[name+"4"] = pair
    row["small"] = sum(2.45 <= x.mag < 2.95 for x in history)
    return row


def evaluate(data, work, meta, new):
    versions = source(data)
    frame = pd.DataFrame(issue(r, versions.loc[r.vid], work/"raw", new)
                         for r in meta.itertuples())
    counts = labels.counts(data, meta)
    check(len(counts) == len(frame) and not labels.crosscheck(data, meta, counts),
          "verification mismatch")
    source_rows = pd.read_csv(labels.checked(data, "scored.csv.gz"), float_precision="round_trip",
                              usecols=["vid","kind","label","above_main","mag","prob","hit"])
    w = source_rows[(source_rows.kind=="issued") & (source_rows.label=="1 Week")
                    & ~source_rows.above_main & source_rows.vid.isin(counts)
                    & source_rows.mag.isin([3,4])].set_index(["vid","mag"],verify_integrity=True)
    for level in (3,4):
        frame["y"+str(level)] = [int(counts[v][level-3] > 0) for v in frame.vid]
        ref = w.xs(level, level="mag").loc[frame.vid]
        np.testing.assert_allclose(frame["usgs"+str(level)], ref.prob, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(frame["y"+str(level)], ref.hit)
    frame["period"] = np.where(pd.to_datetime(frame.t0, unit="ms").dt.year==2026, "2026", "early")
    if not new:
        geo = pinned(ROOT/"v5.35/manifest.csv",
                     "f422f693c96b1ae0e55290276881adca8cb28f0b793da45986a2e61cafdb600b")
        for k in ("state", "box"):
            frame[k] = frame.vid.isin(geo.loc[geo[k],"vid"])
    return frame


def run(data, work, action):
    meta = lock(data, work)
    manifest = DEST/"manifest.csv"
    if action == "lock":
        meta.to_csv(manifest, index=False, mode="x")
        print(meta.status.value_counts())
        return
    pd.testing.assert_frame_equal(meta, pd.read_csv(manifest, keep_default_na=False))
    from .score import summarize
    new = evaluate(data, work, meta[meta.status=="ok"], True)
    old = evaluate(data, work, prior(), False)
    table = summarize(new, old)
    path = DEST/"summary.csv"
    if action == "write":
        table.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-10, rtol=1e-10)
    print(table.query("target=='joint' and reference=='usgs' and model=='adaptive'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("action", choices=["lock","write","verify"])
    args = parser.parse_args()
    run(args.data, args.work, args.action)
