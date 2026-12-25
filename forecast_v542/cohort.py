"""Revisit autumn 2026 at a ten-day lag without requesting outcomes."""
import json
from pathlib import Path
import sys

import pandas as pd

from forecast_v523 import decoder
from forecast_v523.cohort import DAY
from forecast_v523.download import download
from forecast_v523.fetch import check as product_index, products
from forecast_v523.labels import angle, checked, WEEK
from forecast_v523.replay import check, read_file
from forecast_v524.discover import discover
from forecast_v526.analyze import pinned
from forecast_v531.cohort import aliases
from forecast_v536.cohort import ROOT
from forecast_v539.cohort import PINS

AUTUMN = "0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269"
FIRST = "9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60"


def select(items, event, origin):
    options = [p for p in items if p["source"] == "us" and p["status"] == "UPDATE"
               and p["type"] == "oaf" and abs(int(p["updateTime"])-origin-10*DAY) <= DAY//24]
    if not options:
        return dict(event=event, status="no_issue")
    p = min(options, key=lambda o: int(o["updateTime"]))
    t = str(p["updateTime"])
    row = dict(event=event, vid=event+"/"+t, source="us", code=p["code"], update_time=t, t0="")
    record = product_index(row, items)
    check(record["status"] == "ok", "invalid selected metadata")
    return record


def candidates(work):
    folder = work/"meta"
    events = discover(folder)
    check(len(set(events)) == len(events) == 21, "changed V5.24 event list")
    out = []
    for event in events:
        obj = json.loads((folder/(event+".json")).read_bytes())
        out.append(select(products(event, folder), event, obj["properties"]["time"]))
    return pd.DataFrame(out)


def metadata(row, work):
    raw = work/"raw"/str(row.update_time)
    f = read_file(raw/"forecast.json", row.forecast_sha256)
    fd = read_file(raw/"forecast_data.json", row.data_sha256)
    week, = [w for w in f["forecast"] if w["label"] == "1 Week"]
    t = week["timeStart"]
    check(week["timeEnd"] == t+WEEK, "wrong horizon")
    bounds = fd["parameters"]["aftershock_search_region"]
    check("SphRegionCircle" in bounds and bounds["radius"] > 0, "wrong geometry")
    main = fd["mainshock"]
    aliases = set(main["mainshock_id_list"]) | {main["mainshock_event_id"], row.event}
    circle = (t, bounds["center"]["lat"], bounds["center"]["lon"], bounds["radius"])
    return f, fd, aliases, circle


def intersects(a, b):
    t, lat, lon, radius = a
    u, x, y, limit = b
    return abs(t-u) < WEEK and angle(lat, lon, x, y)*111.12 <= radius+limit


def history(data, work):
    prior = pinned(ROOT/"v5.24/manifest.csv", AUTUMN)
    windows = []
    for row in prior[prior.status == "ok"].itertuples():
        _, _, _, circle = metadata(row, work)
        check(row.t0 == circle[0], "prior timing")
        windows.append(circle)
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False, float_precision="round_trip")
    known = set()
    for k, pin in {23:FIRST, **PINS}.items():
        m = pinned(ROOT/f"v5.{k}/manifest.csv", pin)
        z = m[m.status=="ok"].merge(v, on=["event","vid"], validate="one_to_one")
        check(len(z)==sum(m.status=="ok"), "missing earlier sequence")
        for row in z.itertuples():
            known.update(aliases(row))
            windows.append((row.t0, row.reg_lat, row.reg_lon, row.reg_radius))
    return known, windows


def screen(data, work):
    base, windows = history(data, work)
    rows = candidates(work)
    used = set()
    for r in rows.itertuples():
        if r.status != "ok":
            continue
        f, fd, identifiers, circle = metadata(r, work)
        t = circle[0]
        rows.loc[r.Index,"t0"] = str(t)
        date = pd.Timestamp(t, unit="ms", tz="UTC").date().isoformat()
        ids = json.loads((work/"meta"/(r.event+".json")).read_bytes())["properties"]["ids"]
        identifiers.update(ids.strip(",").split(","))
        origin = fd["mainshock"]["mainshock_time"]
        if not "2026-10-01" <= date <= "2026-11-12":
            reason = "outside"
        elif not int(r.update_time) <= int(r.index_time) < t:
            reason = "late"
        elif f["creationTime"]-origin != 10*DAY:
            reason = "wrong_lag"
        elif not identifiers.isdisjoint(base | used):
            reason = "duplicate"
        elif any(intersects(circle, w) for w in windows):
            reason = "overlap"
        else:
            check(origin < fd["results"]["catalog_end_time"] <= f["creationTime"]
                  <= int(r.update_time), "catalog clock")
            decoder.read(fd, f, int(r.update_time))
            used.update(identifiers)
            reason = "ok"
        rows.loc[r.Index,"status"] = reason
    rows["index_time"] = rows["index_time"].astype("Int64")
    return rows.drop(columns=["forecast_url","data_url"])


def retrieve(work):
    autumn = pinned(ROOT/"v5.24/manifest.csv", AUTUMN)
    old = autumn.loc[autumn.status=="ok",["event","vid","code","update_time"]].assign(source="us")
    new = candidates(work)
    for label, df in (("prior",old), ("day10",new[new.status=="ok"])):
        df.to_csv(work/(label+".csv"),index=False,mode="x")
        download(work/(label+".csv"), work/"raw", work/(label+"-digest.csv"))


if __name__=="__main__":
    data, work = map(Path, sys.argv[1:3])
    if sys.argv[3]=="retrieve":
        retrieve(work)
    elif sys.argv[3]=="screen":
        result = screen(data, work)
        result.to_csv(work/"screen.csv", index=False, mode="x")
        print(result.status.value_counts())
    else:
        raise ValueError("expected retrieve or screen")
