"""Score one-day integrals with Sunday or daily release histories."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v514 import run as y25
from forecast_v515 import run as y24
from forecast_v514.run import base, DAY, append
from .report import calendar, prior, DEST


def prepare(bundle, current, stamp, issue, year_start, offset):
    """V5.14 history and closed-block calibration. Keep it fixed until reissue."""
    prior, ids, fits, trees, state, _ = bundle
    if (current.origin >= stamp).any() or ids.intersection(current.eid):
        raise ValueError("Invalid history")
    seen = base.eligible(current, year_start, stamp, 3.)
    data = append(prior, seen)
    start = (issue.tz_localize(None)-data["aux"])/DAY
    if (data["t"] >= start).any() or (np.diff(data["t"]) < 0).any():
        raise ValueError("Time order")
    data.update(T_test=start, T_end=start+1, test_idx=np.empty(0, dtype=int))
    arms = base.bases(data, fits)
    regional = arms["regional"]
    epoch = prior["T_end"]
    blocks = int((stamp-year_start)//(30*DAY))
    edges = epoch+30.*np.arange(blocks+1)
    if blocks < 1 or edges[-1] > epoch+(stamp-year_start)/DAY:
        raise ValueError("Invalid feedback period")
    n = int(((data["t"] >= epoch) & (data["t"] < edges[-1])).sum())
    row = dict(history=len(seen), closed_blocks=blocks, feedback_n=n,
               latest_origin=str(pd.Timestamp(data["time"][-1])))
    for key, arm in arms.items():
        past = float(arm.expected_region(edges).sum())
        count = n
        if key in state["q"]:
            count += state["n"]
            past += state["q"][key]
        row[key+"_feedback"] = past
        row[key+"_scale"] = base.scale(count, past)
    for key, seed in base.SEEDS.items():
        estimates = base.model.calibration(regional, trees, np.r_[edges, start], seed+offset)
        past = state["q"][key]+float(estimates.sum())
        row[key+"_feedback"] = past
        row[key+"_scale"] = base.scale(state["n"]+n, past)
    return row, arms, set(current.eid)


def day_score(prepared, date, labels, trees, seed):
    info, arms, ids = prepared
    if (ids.intersection(labels.index) or not
            labels.origin.between(date, date+DAY, inclusive="left").all()):
        raise ValueError("Invalid daily targets")
    regional = arms["regional"]
    start = (date.tz_localize(None)-regional.dat["aux"])/DAY
    row = dict(info, issue=str(date.date()), assessment_seed=seed, check_seed=seed+100000)
    for key, arm in arms.items():
        row[key+"_exposure"] = float(arm.expected_region([start,start+1])[0])
    expected = row["regional_exposure"]
    draws = 128. if round(128*expected) >= 2 else 2./expected
    for field, keys in (("assessment_seed", base.SEEDS), ("check_seed", ("check",))):
        q = base.parent.rows(regional, start, start+1, draws, row[field])
        if q.is_target.any() or not q.t.between(start, start+1, inclusive="left").all():
            raise ValueError("Assessment query")
        row["controls"] = len(q)
        g = base.model.predict(regional, q, trees)
        for key in keys:
            s = row[("v510" if key == "check" else key)+"_scale"]
            sample = q.L.to_numpy()*(s*g-1.)
            row[key+"_exposure"] = float(expected+sample.sum())
            row[key+"_mc_var"] = float(len(sample)*sample.var(ddof=1))
    base.score(row, arms, labels, trees)
    row["check"] = row["v510"]+row["v510_exposure"]-row["check_exposure"]
    return row


def week(bundle, folder, year, index, records):
    start, offset, seed, load, source = (
        (y25.START,61,943000,y25.snapshot,y25) if year == 2025 else
        (y24.START,49,944000,y24.load,y24))
    reference = base.archive._catalog(folder, year, source.REFERENCE, source.DIGEST)
    rows = []
    for j, record in enumerate(records):
        date = pd.Timestamp(record.issue, tz="UTC")
        current = load(folder,record.commit,record.sha256)
        fresh = prepare(bundle,current,pd.Timestamp(record.utc),date,start,offset)
        fresh[0]["snapshot"] = record.utc
        if j == 0:
            sunday = fresh
        labels = base.eligible(reference,date,date+DAY,3.)
        if bundle[1].intersection(labels.index):
            raise ValueError("Target in annual history")
        for side, prepared in (("early",sunday),("late",fresh)):
            row = day_score(prepared,date,labels,bundle[3],seed+index+j)
            rows.append(dict(side=side,**row))
    print("Completed", records[0].issue,flush=True)
    return rows


def execute(bundle, folder, year, workers, output=DEST):
    meta = json.loads((prior(year)/"run.json").read_text())
    if meta["annual_state"] != bundle[-2] or meta["fits"] != bundle[-1]:
        raise ValueError("Different fit or feedback")
    from types import SimpleNamespace
    from .releases import complete
    dates = [SimpleNamespace(**r) for r in calendar(year).to_dict("records")]
    source = y25 if year == 2025 else y24
    # Populate shared files before spawning workers, including the repeated DST release.
    for sha, digest in dict([(source.REFERENCE,source.DIGEST)] +
                            [(r.commit,r.sha256) for r in dates]).items():
        path = folder/f"{sha}-{year}.catalog"
        if not path.exists():
            (y25.snapshot if year == 2025 else y24.load)(folder,sha,digest)
        complete(path.read_bytes(),sha)
    jobs = [(bundle,folder,year,i,dates[i:i+7]) for i in range(0,len(dates),7)]
    with get_context("spawn").Pool(workers) as pool:
        weeks = pool.starmap(week, jobs, chunksize=1)
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([d for w in weeks for d in w]).to_csv(output/f"{year}.csv",mode="x",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year",type=int,choices=[2024,2025])
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    fit = y25.train if args.year == 2025 else y24.rebuild
    execute(fit(args.archive),args.archive,args.year,args.workers,args.output)
