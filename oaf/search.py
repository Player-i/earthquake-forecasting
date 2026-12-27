"""Each candidate is an independent, new-agent proposal. Tune on dev only."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .score import inputs, reference, outcomes, scores, objective, pair, validate, OUT, BASE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS = [.25,.5,.75,1.]
METRICS = ["joint","joint_active","m4","m4_active"]


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def step(round_no,x,p):
    module = import_module(f"oaf.r{round_no:02d}")
    q = np.asarray(module.propose(x.copy(),p.copy()),float)
    validate(q,len(x))
    return q,module.__doc__.splitlines()[0]


def search(n):
    x = inputs("dev")
    y = outcomes(x)
    ref = scores(reference(x),y)[0]
    active = x.n3.to_numpy()>=1
    def measure(a):
        return objective(scores(a,y)[0]-ref,active)
    p = pair(x,"climbed")
    old = measure(p)
    rows = []
    for i in range(1,n+1):
        q,desc = step(i,x,p)
        candidates = []
        for w in WEIGHTS:
            blend = (1-w)*p+w*q
            d = measure(blend)
            if d[0] >= old[0]-.005 and d[3] >= old[3]-.005 and d.mean() >= old.mean()+.0001:
                candidates.append((d.mean(),w,d,blend))
        if candidates:
            _,w,new,p = max(candidates,key=lambda c:c[0])
        else:
            w,new = 0.,old
        row = dict(round=i,agent=f"round{i:02d}",proposal=desc,weight=w,step=new.mean()-old.mean(),
                   objective=new.mean(),digest=digest(HERE/f"r{i:02d}.py"))
        row.update(dict(zip(METRICS,np.exp(new))))
        row.update(dict(zip(["proposal_"+k for k in METRICS],np.exp(measure(q)))))
        rows.append(row)
        old = new
    return pd.DataFrame(rows), p


def predict(x,weights):
    p = pair(x,"climbed")
    for i,w in enumerate(weights,1):
        if w:
            q,_ = step(i,x,p)
            p = (1-w)*p+w*q
    return p


def lock(table):
    # Save all assessment predictions without loading their labels.
    for split in ("dev","test"):
        x = inputs(split)
        data = x[["id","split"]].copy()
        p = predict(x,table.weight)
        # Predictions must be invariant to which issues are forecast together.
        separate = np.concatenate([predict(x.iloc[[i]].reset_index(drop=True),table.weight)
                                   for i in range(len(x))])
        np.testing.assert_allclose(p,separate,atol=1e-12,rtol=0)
        for name in BASE:
            data[[name+"3",name+"4"]] = pair(x,name)
        data[["selected3","selected4"]] = p
        data[["refined3","refined4"]] = predict(inputs(split,"refined"),table.weight)
        for name,key in (("no_learning","etas"),("count_only","v529")):
            ablated = x.copy()
            for learned in ("v3","climbed"):
                ablated[[learned+"3",learned+"4"]] = pair(x,key)
            data[[name+"3",name+"4"]] = predict(ablated,table.weight)
        single = x.copy()
        for col in x.columns[x.columns.str.startswith("prior_")]:
            single[col] = float("nan")
        single["prior_available"] = 0
        single["prior_match"] = 0
        data[["single3","single4"]] = predict(single,table.weight)
        data.to_csv(OUT/f"predictions_{split}.csv",index=False)
    files = [HERE/"PROTOCOL.md", *sorted(HERE.glob("*.py"))]
    files += [OUT/(name+".csv") for name in ("base","refined","issues","earlier",
             "controls","rounds","baseline_dev","predictions_dev","predictions_test")]
    files.extend([OUT/"manifest.csv",OUT/"training.json",ROOT/"results/stockman/selection.json",
                  ROOT/"results/stockman/fits/30_2014.json",ROOT/"stockman/assess.py",
                  ROOT/"stockman/climb.py",ROOT/"stockman/panel.py",ROOT/"stockman/extra.py",
                  ROOT/"stockman/model.py",ROOT/"forecast_v4/npp/npp.py",ROOT/"forecast_v4/npp/npp.c"])
    record = dict(rounds=len(table),weights=table.weight.tolist(),
                  hashes={str(f.relative_to(ROOT)):digest(f) for f in files})
    (OUT/"lock.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("n",type=int)
    parser.add_argument("--lock",action="store_true")
    args = parser.parse_args()
    table,p = search(args.n)
    previous = OUT/"rounds.csv"
    if previous.exists():
        old = pd.read_csv(previous,float_precision="round_trip")
        pd.testing.assert_frame_equal(table.iloc[:len(old)],old,check_exact=True)
    table.to_csv(previous,index=False)
    print(table.drop(columns="digest").tail(2).T.to_string())
    if args.lock:
        lock(table)
