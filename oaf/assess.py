"""Check the lock before comparing any newly selected forecast to 2026 outcomes."""
import json
import numpy as np
import pandas as pd
from .score import OUT, BASE, read, inputs, outcomes, reference, pair, compare, scores
from .search import ROOT, digest, predict


def verify():
    lock = json.loads((OUT/"lock.json").read_text())
    for name,value in lock["hashes"].items():
        if digest(ROOT/name) != value:
            raise ValueError("Changed after selection: "+name)
    if lock["weights"] != read("rounds").weight.tolist():
        raise ValueError("Changed round selection")
    return lock["weights"]


def assess(split,weights):
    x = inputs(split)
    f = read("predictions_"+split)
    pd.testing.assert_series_equal(f.id,x.id)
    models = {key:pair(f,key) for key in BASE+["selected","single","refined","no_learning","count_only"]}
    np.testing.assert_allclose(models["selected"],predict(x,weights),atol=1e-12,rtol=0)
    u = reference(x)
    models["v530_blend"] = .5*(u+models["v529"])
    y = outcomes(x)
    table = compare(x,y,models)
    out = f[["id","split","selected3","selected4"]].copy()
    out[["t0","n3","n4"]] = x[["t0","n3","n4"]]
    out[["y3","y4"]] = y
    out[["usgs3","usgs4"]] = u
    out[["joint_nats","m3_nats","m4_nats"]] = scores(models["selected"],y)[0]-scores(u,y)[0]
    return table,out


if __name__=="__main__":
    weights = verify()
    tables,rows = zip(*(assess(split,weights) for split in ("dev","test")))
    table = pd.concat(tables,ignore_index=True)
    table.to_csv(OUT/"scores.csv",index=False)
    pd.concat(rows).to_csv(OUT/"paired.csv",index=False)
    print(table.query("panel=='test' and target!='M3' and stratum in ['all','active']")[
        ["model","stratum","target","n","hits3","hits4","gain","lo","hi","ceiling","brier","usgs_brier"]
          ].round(5).to_string(index=False))
