"""Post-selection diagnostics only. Nothing in this file selects a model."""
import numpy as np
import pandas as pd
from m4 import freeze, search, model
from oaf import score


def checks():
    freeze.verify_original()
    weights = freeze.verify()["weights"]
    path = freeze.read("parameters")
    h = freeze.read("paired").query("panel=='history'").reset_index(drop=True)
    x = freeze.frame("history")
    pd.testing.assert_series_equal(x.id, h.id)
    refined = score.read("issues").merge(score.read("refined"), on="id", validate="one_to_one")
    pd.testing.assert_series_equal(refined.id, h.id)
    y = h[["y3", "y4"]].to_numpy(int)
    ref = score.scores(score.pair(h, "usgs"), y)[0]
    start = score.pair(h, "climbed")
    final = score.pair(h, "selected")
    risks = {
        "etas": score.pair(x, "etas"),
        "start": start,
        "corrected": score.pair(h, "corrected"),
        "final_M4_with_start_conditional": model.combine(model.separate(start)[0], final[:, 1]),
        "selected": final,
        "refined_fixed_calibration": search.predict(refined, path, weights),
    }
    subsets = {
        "active": h.n3.gt(0),
        "exact_48h": h.n3.gt(0) & (x.creation_time - x.ms_time).eq(2*model.DAY),
        "indexed_5min_prior": h.n3.gt(0) & (h.t0 - h.index_time).ge(300_000),
        "no_prior_M4": h.n3.gt(0) & h.n4.eq(0),
        "prior_M4": h.n4.gt(0),
    }
    for label, keep in subsets.items():
        for name, p in risks.items():
            d = (score.scores(p, y)[0] - ref)[keep]
            yield dict(subset=label, model=name, n=len(d), hits4=y[keep, 1].sum(),
                       joint_gain=np.exp(d[:, 0].mean()), m4_gain=np.exp(d[:, 2].mean()),
                       expected4=p[keep, 1].sum(), usgs_expected4=h.usgs4[keep].sum())


def contributions():
    h = freeze.read("paired").query("active").copy()
    y = h[["y3", "y4"]].to_numpy(int)
    h["observed"] = np.array(["quiet", "M3_only", "M4_plus"])[y.sum(axis=1)]
    u = score.scores(score.pair(h, "usgs"), y)[0]
    d = score.scores(score.pair(h, "selected"), y)[0] - u
    h["joint_delta_nats"], h["m4_delta_nats"] = d[:, 0], d[:, 2]
    h["start_utc"] = pd.to_datetime(h.t0, unit="ms", utc=True)
    return h[["panel","period","id","start_utc","n3","n4","observed","usgs3","selected3",
              "usgs4","climbed4","corrected4","selected4","joint_delta_nats","m4_delta_nats"]]


if __name__ == "__main__":
    table = pd.DataFrame(checks())
    table.to_csv(freeze.OUT/"sensitivity.csv", index=False)
    contributions().to_csv(freeze.OUT/"active_cases.csv", index=False)
    print(table.query("subset=='active' or model=='selected'").round(5).to_string(index=False))
