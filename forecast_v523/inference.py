"""V5.23 fixed Gamma-Poisson forecasts and paired, grouped inference."""
import numpy as np
import pandas as pd

WEEK_MS = 604800000


def predictions(d):
    """The unobserved gap between cutoff d and forecast start s contributes no history."""
    count = d.n.to_numpy(float)
    age = d.d.to_numpy(float)
    start = d.s.to_numpy(float)
    shape = .25 * 10.**(3-d.threshold.to_numpy(float))
    hist = np.log1p(age/.05)
    future = np.log1p(7/(start+.05))

    def prob(a, b, n):
        return -np.expm1(-(shape+n)*np.log1p(b/(2+a)))

    main = prob(hist, future, count)
    return {"gamma": main, "prior": prob(0, future, 0),
            "constant": prob(age, 7, count),
            "blend": .5*(main + d.p.to_numpy(float))}


def groups(d):
    """Connected components of intersecting USGS circles with overlapping target weeks."""
    t = d.t0.to_numpy(np.int64)
    lat, lon = np.radians(d[["lat","lon"]].to_numpy(float)).T
    r = d.radius.to_numpy(float)
    comp = np.arange(len(t))
    for i in range(len(t)):
        h = (np.sin((lat[i]-lat)/2)**2 +
             np.cos(lat[i])*np.cos(lat)*np.sin((lon[i]-lon)/2)**2)
        dist = 111.12*np.degrees(2*np.arcsin(np.sqrt(np.clip(h, 0, 1))))
        near = (dist <= r[i]+r) & (np.abs(t-t[i]) < WEEK_MS)
        links = np.unique(comp[near])
        comp[np.isin(comp, links)] = links.min()
    return comp


def contrasts(d, panel, threshold):
    """Resample the same groups for all models, weighting decisions equally."""
    if d.empty:
        return
    _, z = np.unique(d.component, return_inverse=True)
    size = np.bincount(z)
    k = len(size)
    ix = np.random.default_rng(523).integers(k, size=(10000,k))
    total = size[ix].sum(axis=1)
    y = d.y.to_numpy(float)

    def paired(x):
        sums = np.bincount(z, weights=x)
        means = sums[ix].sum(axis=1)/total
        return sums, np.percentile(means, [2.5,97.5])

    def score(prob):
        p = np.clip(prob, 1e-6, 1-1e-6)
        return np.where(y==1, np.log(p), np.log1p(-p)), (p-y)**2

    ref = d.p.to_numpy(float)
    log0, brier0 = score(ref)
    for model, p in predictions(d).items():
        log1, brier1 = score(p)
        delta = log1-log0
        by_group, bounds = paired(delta)
        _, b_bounds = paired(brier1-brier0)
        leave = (np.exp((delta.sum()-by_group)/(len(y)-size))
                 if k>1 else np.array([np.nan]))
        yield dict(panel=panel, threshold=threshold, model=model,
                   sequences=len(y), groups=k, hits=int(y.sum()),
                   expected=p.sum(), usgs_expected=ref.sum(),
                   mean_log=log1.mean(), usgs_mean_log=log0.mean(),
                   delta_nats=delta.sum(), nats_per_case=delta.mean(),
                   gain=np.exp(delta.mean()), ceiling=np.exp(-log0.mean()),
                   low=np.exp(bounds[0]), high=np.exp(bounds[1]),
                   leave_min=leave.min(), leave_max=leave.max(),
                   brier=brier1.mean(), usgs_brier=brier0.mean(),
                   brier_delta=(brier1-brier0).mean(),
                   brier_low=b_bounds[0], brier_high=b_bounds[1])


def summarize(d):
    """One row per version and threshold. Skip the embargo and absent strata."""
    if d.empty or d.vid.isna().any() or d.duplicated(["vid","threshold"]).any():
        raise ValueError("Empty or repeated decisions")
    cols = ["t0","lat","lon","radius","threshold","p","n","d","s","y"]
    if (not np.isfinite(d[cols].to_numpy(float)).all()
            or not d.threshold.isin([3,4]).all() or not d.y.isin([0,1]).all()
            or not d.p.between(0,1).all() or (d.n < 0).any() or (d.n%1 != 0).any()
            or (d.d<0).any() or (d.d>d.s).any() or (d.radius<=0).any()):
        raise ValueError("Invalid decisions")
    starts = pd.to_datetime(d.t0, unit="ms", utc=True)
    rows = []
    for panel, first, end in [("early","2024-12-01","2025-12-01"),
                              ("test","2026-01-01","2026-10-01")]:
        for threshold in (3,4):
            part = d[(starts>=first) & (starts<end) & (d.threshold==threshold)]
            if part.empty:
                continue
            part = part.sort_values(["t0","vid"]).reset_index(drop=True)
            part["component"] = groups(part)
            rows.extend(contrasts(part, panel, threshold))
            if threshold==3:
                mcat = pd.to_numeric(part.mcat, errors="raise")
                for tag, mask in [("high",mcat>3), ("low",mcat<=3)]:
                    rows.extend(contrasts(part[mask], panel+"_"+tag, threshold))
    return pd.DataFrame(rows)
