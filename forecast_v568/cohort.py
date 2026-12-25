"""Fresh autumn 7-day USGS issues. Only metadata and original geometry.

Publication index and issue files must be checked independently before
scoring. No outcome, probability or completeness columns are loaded.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v531.cohort import aliases
from forecast_v551.cohort import DAY, EVENT, FIELDS, GEO, META, angle, checked
from forecast_v561.modern import ROOT, prior_frame
from forecast_v564.cohort import reserve as prior_reserve, select, START, K

END = pd.Timestamp("2026-11-12T08:00:00").value // 10**6
PINS = {
    "v5.64/manifest.csv": "03fdd66ef898a0cee72140deec989043b2493fee784a0bb0a9beb517f4cd3ece",
    "v5.66/manifest.csv": "ed8ddfbc73a22c3b0f4cb360e52508c5d7308bb42ce57bc1154f659de0e28ab8",
    "v5.66/screen.csv": "4f1c3c27bbc2fd704b902fe412fe59986f63d0296a8b7f0eb91930bcbd126f76",
    "v5.67/screen.csv": "7150fc587fb7cdd828003b6f535732435be234f23c501c604c6705f1abcde840",
}


def eligible(d, etas):
    return ((d.source == "us") & d.has_fd & ~d.region_filled &
            d.model_name.str.startswith("Reasenberg-Jones", na=False) &
            ~d.event.isin(etas | {EVENT}) & (d.region_class == "['SphRegionCircle']") &
            (d.ms_time >= pd.Timestamp("2026-01-01").value // 10**6) &
            (d.cat_end > d.ms_time) & (d.cat_end <= d.creation_time) &
            (d.creation_time <= d.update_time) & (d.update_time <= d.t0 - 300000) &
            (d.t1 - d.t0 == 7*DAY) & (d.t0 >= START) & (d.t1 <= END) &
            (111.12*angle(34.5, -118, d.reg_lat, d.reg_lon) > 600 + 1.02*d.reg_radius + 2.01))


def reservation(key):
    path = ROOT / "results" / key
    if sha256(path.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError("Changed reservation " + key)
    return pd.read_csv(path, float_precision="round_trip")


def reserve(v, raw):
    # V5.64 supplies every prior reservation through V5.63, including
    # V5.43 aliases and its superseded USGS issue geometry where needed.
    cells, sealed, seen = prior_reserve(v, raw)
    weeks = reservation("v5.67/screen.csv")
    future = reservation("v5.66/manifest.csv")
    starts = prior_frame("results/v5.43/manifest.csv", ["t0"])
    if not (weeks.t1.le(START).all() and future.t0.ge(END).all()
            and starts.t0.ge(END).all()):
        raise ValueError("Changed temporal separation")
    sealed.update(reservation("v5.66/screen.csv").event)
    for ids in future.mainshock_aliases:
        sealed.update(json.loads(ids))
    months = reservation("v5.64/manifest.csv")
    if not np.isfinite(months[["t0", "t1"]+GEO].to_numpy()).all():
        raise ValueError("Missing V5.64 reservation geometry")
    cells.extend(months[["t0", "t1"]+GEO].itertuples(index=False, name=None))
    seen.update(weeks.event)
    seen.update(months.event)
    for ids in months.mainshock_aliases:
        seen.update(json.loads(ids))
    for r in v[v.event.isin(seen)].itertuples():
        seen.update(aliases(r))
    return cells, sealed, seen

def screen(data, raw):
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), usecols=META,
                    low_memory=False, float_precision="round_trip")
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=K+["kind", "above_main", "mag", "label"])
    w = w[(w.kind == "issued") & (w.label == "1 Week") & ~w.above_main & w.mag.isin([3, 4])]
    if w.duplicated(["vid", "mag"]).any():
        raise ValueError("Duplicate bin")
    windows = w[w.mag == 3][K].merge(w[w.mag == 4][K], on=K, validate="one_to_one")
    d = v.merge(windows, on="vid", validate="one_to_one")
    etas = set(v.loc[v.model_name.str.startswith("Epidemic", na=False), "event"])
    d = d[eligible(d, etas)].copy()
    d["age"] = (d.creation_time - d.ms_time) / DAY
    print("Before reservations:", len(d), "issues,", d.event.nunique(), "sequences")
    return select(d, *reserve(v, raw))


if __name__ == "__main__":
    rows = screen(Path(sys.argv[1]), Path(sys.argv[2]))
    rows.to_csv(sys.argv[3], index=False, mode="x")
    print("Selected:", len(rows), "new sequences:", int(rows.new_mainshock.sum()))
