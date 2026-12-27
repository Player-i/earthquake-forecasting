"""Rebuild the recipe from the ledger and freeze all prediction code and history."""
import json
import numpy as np
import pandas as pd
from m4 import freeze
from oaf import score
from . import search
from .search import digest, ROOT, HERE, OUT, SOURCE


def bind():
    rounds=OUT/"rounds.csv"
    ledger=pd.read_csv(rounds,float_precision="round_trip")
    data=search.history()
    table,endpoint=search.run(data,len(ledger))
    pd.testing.assert_frame_equal(table,ledger,check_exact=True)
    if table.gain.iloc[-1]<1.30:
        raise ValueError("Development target has not been reached")
    weights=table.weight.tolist()
    x=freeze.frame("history")
    old=freeze.read("history_predictions")
    start=score.pair(old,"selected")
    p=search.predict(x,start,weights)
    mask=x.n3.to_numpy()>=1
    np.testing.assert_array_equal(p[mask,1],endpoint)
    np.testing.assert_array_equal(p[~mask],start[~mask])
    singles=np.vstack([search.predict(x.iloc[[i]],start[[i]],weights) for i in np.where(mask)[0]])
    np.testing.assert_allclose(singles,p[mask],atol=1e-13,rtol=0)
    out=old[["id","t0","t1","cat_end","index_time","n3","n4","active"]].copy()
    out[["previous3","previous4"]]=start
    out[["binary3","binary4"]]=p
    dest=OUT/"history_predictions.csv"
    data=out.to_csv(index=False).encode()
    if dest.exists() and dest.read_bytes()!=data:
        raise ValueError("Changed historical forecasts")
    dest.write_bytes(data)
    files=[HERE/name for name in ["__init__.py","search.py","lock.py","PROTOCOL.md"]]
    files.extend(HERE/f"r{i:02}.py" for i in range(1,len(ledger)+1))
    files.extend([rounds,dest,freeze.OUT/"lock.json",score.OUT/"controls.csv",score.OUT/"labels.csv"])
    rec=dict(source=SOURCE,weights=weights,rounds=len(ledger),objective="active weekly M4+",
             stop="first historical development gain >= 1.30",hashes={str(f.relative_to(ROOT)):digest(f) for f in files})
    path=OUT/"lock.json"
    content=json.dumps(rec,indent=2)+"\n"
    if path.exists() and path.read_text()!=content:
        raise ValueError("Refuse to replace the freeze")
    path.write_text(content)
    print(path,digest(path))


def verify():
    obj=json.loads((OUT/"lock.json").read_text())
    if obj["source"]!=SOURCE or digest(freeze.OUT/"lock.json")!=SOURCE:
        raise ValueError("Unexpected source recipe")
    freeze.verify_original()
    freeze.verify()
    for name,v in obj["hashes"].items():
        if digest(ROOT/name)!=v:
            raise ValueError("Frozen file changed: "+name)
    log=pd.read_csv(OUT/"rounds.csv",float_precision="round_trip")
    if obj["weights"]!=log.weight.tolist() or len(log)!=obj["rounds"]:
        raise ValueError("Unverified selection weights")
    return obj


if __name__=="__main__":
    bind()
    verify()
