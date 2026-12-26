"""Offline paired analysis. Early = Sunday freeze, late = daily refresh."""
import json
from pathlib import Path

import pandas as pd
import numpy as np
from forecast_v514 import report as paired
from . import independent

old = paired.old
DEST = old.ROOT/"results/v5.16"
PINS = {2025:"d134de67cbc26a08b99b5408d54e496ae34a41fa4382437e218431bf81db6eb6", 2024:"392aa516621b47411670958a4cd449d1372ce852185c2a9be9fa60715b8a6ac7"}


def prior(year):
    return old.ROOT/"results"/independent.PRIORS[year][0]


def calendar(year):
    path = Path(__file__).with_name(f"{year}.csv")
    if old.digest(path) != PINS[year]:
        raise ValueError("Wrong daily manifest")
    dates = old.read(path)
    issue = pd.to_datetime(dates.issue, utc=True)
    first, length = {2025:("2025-02-02",329),2024:("2024-09-15",105)}[year]
    if not np.array_equal(issue, pd.date_range(first, periods=length, tz="UTC")):
        raise ValueError("Missing deadline")
    stamp = pd.to_datetime(dates.utc, utc=True)
    if not ((stamp < issue) & (issue-stamp <= pd.Timedelta(hours=36))).all():
        raise ValueError("Late or stale release")
    return dates


def validate(w, year):
    dates = calendar(year)
    sunday = dates.iloc[::7].issue.repeat(7).to_numpy()
    if len(w) != 2*len(dates):
        raise ValueError("Incomplete assessment")
    for side in ("early", "late"):
        arm = w[w.side.eq(side)].reset_index(drop=True)
        stamps = dates.utc if side == "late" else dates.utc.iloc[::7].repeat(7).reset_index(drop=True)
        if not arm.issue.equals(dates.issue) or not arm.snapshot.equals(stamps):
            raise ValueError("Wrong information deadline")
        seed = (943000 if year == 2025 else 944000) + np.arange(len(dates))
        if not np.array_equal(arm.assessment_seed,seed) or not np.array_equal(arm.check_seed,seed+100000):
            raise ValueError("Wrong assessment streams")
    stamp = pd.to_datetime(w.snapshot, utc=True)
    seen = pd.to_datetime(w.latest_origin, utc=True, format="mixed")
    blocks = (stamp-pd.Timestamp(f"{year}-01-01",tz="UTC"))//pd.Timedelta(days=30)
    if not ((seen < stamp) & (w.closed_blocks == blocks) & (w.feedback_n <= w.history)).all():
        raise ValueError("Noncausal feedback")
    if (not np.isfinite(w.select_dtypes("number")).all().all()
            or not w.max_cell_error.between(0,.001).all()
            or not np.array_equal(w.controls,np.maximum(2,np.rint(128*w.regional_exposure)))
            or (w.filter(regex="_exposure$") <= 0).any().any()):
        raise ValueError("Bad daily integral")
    state = json.loads((prior(year)/"run.json").read_text())["annual_state"]
    for k in (*old.BASES,"v510","repeat"):
        n = w.feedback_n + (0 if k.startswith("refit_") else state["n"])
        expected = ((200+n)/(200+w[k+"_feedback"])).clip(.6,1.5)
        np.testing.assert_allclose(expected,w[k+"_scale"],rtol=0,atol=1e-12)
    v = paired.count.ablate(w)
    v["issue"] = v.issue.map(dict(zip(dates.issue,sunday)))
    for k in old.BASES:
        v[k+"_weighted"] = v[k+"_scale"]*v[k+"_exposure"]
    keys = ["events", *old.RIVALS,"v510","repeat","check","fixed_095","unscaled"]
    columns = keys + list(v.filter(regex="_(exposure|weighted)$"))
    weekly = v.groupby(["issue","side"])[columns].sum().reset_index()
    for k in old.BASES:
        weekly[k+"_scale"] = weekly[k+"_weighted"]/weekly[k+"_exposure"]
    return weekly


def report(folder=DEST,write=False):
    panels = []
    for year in (2025,2024):
        points = independent.audit(folder,year)
        weeks = validate(old.read(folder/f"{year}.csv"),year)
        for panel, checks in points.items():
            w = weeks if panel == "all" else weeks[weeks.issue.ne("2025-02-16")]
            s = paired.compare(w,"all")
            s["panel"] = f"{year}_{panel}"
            np.testing.assert_allclose(s.gain.iloc[[0,1,2,5,6]], list(checks["gains"].values()),rtol=1e-11)
            panels.append(s)
    summary = pd.concat(panels,ignore_index=True)
    path = folder/"summary.csv"
    if write:
        summary.to_csv(path,index=False,mode="x")
    else:
        pd.testing.assert_frame_equal(summary,old.read(path),atol=1e-10,rtol=1e-10)
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--folder",type=Path,default=DEST)
    args = p.parse_args()
    print(report(args.folder,args.write).to_string(index=False))
