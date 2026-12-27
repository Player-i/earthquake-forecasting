"""Paired inference and independent log-gain cross-checks."""
import math
import numpy as np
import pandas as pd

from forecast_v523.inference import groups
from forecast_v530.joint import categories, compare, scores


def scalar(p3, p4, category):
    mass = [max(1e-6, q) for q in (1-p3, p3-p4, p4)]
    return math.log(mass[category]/math.fsum(mass))


def panel(d, name):
    if d.empty or not d.vid.is_unique or (d.y3 < d.y4).any():
        raise ValueError("Invalid or duplicate forecast")
    group = groups(d)
    y3, y4 = d.y3.to_numpy(int), d.y4.to_numpy(int)
    prob = {}
    for arm in ("adaptive", "usgs", "nested", "static", "no_small", "half"):
        a, b = (d[arm+str(k)].to_numpy(float) for k in (3, 4))
        prob[arm] = {"joint": categories(a,b), "M3":a, "M4":b}
    for target, truth in (("joint", y3+y4), ("M3", y3), ("M4", y4)):
        for model, ref in (("adaptive","usgs"), ("adaptive","nested"),
                           ("adaptive","half"), ("adaptive","no_small"),
                           ("adaptive","static"), ("nested","usgs"), ("half","usgs")):
            a, b = prob[model][target], prob[ref][target]
            row, = compare({"blend":a, ref:b}, truth, group)
            dif = scores(a, truth)[0]-scores(b, truth)[0]
            if target == "joint":
                logs = [scalar(r[model+"3"],r[model+"4"],y) - scalar(r[ref+"3"],r[ref+"4"],y)
                        for r,y in zip(d.to_dict("records"), truth, strict=True)]
                np.testing.assert_allclose(dif, logs, atol=1e-12, rtol=0)
            loo = [math.exp(dif[group != k].mean()) for k in np.unique(group)
                   if (group != k).any()]
            yield dict(panel=name, target=target, model=model, m3_hits=y3.sum(), m4_hits=y4.sum(),
                       small_histories=(d.small > 0).sum(), ceiling=math.exp(-row["reference_mean_log"]),
                       quiet_nats=dif[truth==0].sum(), active_nats=dif[truth>0].sum(),
                       drop_low=min(loo, default=np.nan), drop_high=max(loo, default=np.nan), **row)


def summarize(new, old):
    out = list(panel(new, "day10"))
    for period in ("early", "2026"):
        out.extend(panel(new[new.period==period], "day10_"+period))
        part = old[old.period==period]
        for scope in ("all", "state", "box"):
            out.extend(panel(part if scope=="all" else part[part[scope]], "prior_"+scope+"_"+period))
    return pd.DataFrame(out)
