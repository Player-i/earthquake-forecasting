"""Prove exclusion by earlier reservation. No index, labels or probabilities."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from forecast_v551.cohort import WEEKS
from forecast_v561.modern import RESERVATION_PINS
from forecast_v564.cohort import DAY, EVENT, GEO, META, K, angle, checked, prior_frame, ROOT
from forecast_v565.screen import NEW_PINS, ms


def occupied(v):
    # A subset suffices: any collision proves ineligibility. Unmatched prior
    # records are omitted. Never infer eligibility from the absence of a hit.
    tables = []
    for k in [*RESERVATION_PINS, "results/v5.63/screen.csv", "results/v5.64/screen.csv"]:
        ver = int(k.split('/')[1].split('.')[1])
        if ver in (32, 43, 50):
            continue
        if ver <= 61:
            p = prior_frame(k, K+GEO)
        else:
            if sha256((ROOT/k).read_bytes()).hexdigest() != NEW_PINS[k.split('/',1)[1]]:
                raise ValueError(k)
            p = pd.read_csv(ROOT/k, usecols=lambda c: c in K+GEO)
        if p.empty:
            continue
        if ver in WEEKS | {24, 35, 42}:
            p['t1'] = p.t0 + 7*DAY
        if not set(GEO) <= set(p.columns):
            p = p.merge(v[['vid']+GEO], on='vid', how='inner', validate='many_to_one')
        tables.append(p[K+GEO].assign(version=ver))
    z = pd.concat(tables, ignore_index=True).drop_duplicates(K)
    if not np.isfinite(z[['t0','t1']+GEO].to_numpy()).all() or (z.reg_radius <= 0).any():
        raise ValueError("Bad prior geometry")
    return z


def collisions(d, prior):
    # Half-open UTC intervals and original circular reporting regions.
    t, u, lat, lon, rad = prior[['t0','t1']+GEO].to_numpy(float).T
    hit = []
    for r in d.itertuples():
        i = np.flatnonzero((t < r.t1) & (r.t0 < u))
        a = 111.12*angle(r.reg_lat, r.reg_lon, lat[i], lon[i])
        hit.append(bool((a <= rad[i]+r.reg_radius).any()))
    return np.asarray(hit, dtype=bool)


def run(data):
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), usecols=META, low_memory=False,
                    float_precision="round_trip")
    w = pd.read_csv(checked(data, "scored.csv.gz"), usecols=K+["kind","above_main","mag","label"])
    w = w[(w.kind == "issued") & (w.label == "1 Month") & ~w.above_main & w.mag.isin([3,4])]
    if w.duplicated(["vid","mag"]).any():
        raise ValueError("Duplicate bin")
    windows = w[w.mag == 3][K].merge(w[w.mag == 4][K], on=K, validate="one_to_one")
    d = v.merge(windows, on="vid", validate="one_to_one")
    etas = set(v.loc[v.model_name.str.startswith("Epidemic", na=False), "event"])
    d = d[(d.source=="us") & d.has_fd & ~d.region_filled &
          d.model_name.str.startswith("Reasenberg-Jones", na=False) &
          ~d.event.isin(etas | {EVENT}) & (d.region_class == "['SphRegionCircle']") &
          (d.cat_end > d.ms_time) & (d.cat_end <= d.creation_time) &
          (d.creation_time <= d.update_time) & (d.update_time <= d.t0 - 300000) &
          (d.t1 - d.t0 == 30*DAY) & (d.t0 >= ms("2024-12-01")) &
          (d.t1 + 28*DAY <= ms("2026-12-21T12:00")) &
          ((d.t1<=ms("2025-12-01")) | ((d.ms_time>=ms('2026-01-01')) &
           (111.12*angle(34.5,-118,d.reg_lat,d.reg_lon) > 600+d.reg_radius)))].copy()
    prior = occupied(v)
    d['excluded'] = collisions(d, prior)

    def stats(z):
        return dict(windows=len(z), sequences=z.event.nunique(),
                    short=int((z.cat_end-z.ms_time < 60*DAY).sum()),
                    unaccounted=int((~z.excluded).sum()))
    return dict(all_windows=stats(d), autumn=stats(d[d.t0>=ms('2026-09-23')]),
                october=stats(d[d.t0>=ms('2026-10-03')]))


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
