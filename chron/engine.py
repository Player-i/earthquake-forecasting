"""Greedy probability pooling. Selection never receives current or future labels."""
from importlib import import_module
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from m4 import freeze
from m4binary import lock as original
from oaf import score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/"results/chron"
DAY=86_400_000
FIRST_2026=1767225600000
GRID=(.125,.25,.50,.75,1.)
N=30
COLUMNS="mag mcat n3 n4 n5 n6 n7 age start depth radius cat_count cat_maxmag climbed3 climbed4 etas3 etas4 v33 v34 v5293 v5294".split()
LOCKS={"m4":"9dbd4bbb910e47d00bc93dc5899e348359689e0b1fd077ef89e7532474821ba5",
       "m4binary":"7cf6fb59df61cd414d850ced194048edc83e5ed1fcc93408a93f433cfd038002"}


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def baseline():
    for name,val in LOCKS.items():
        if digest(ROOT/"results"/name/"lock.json")!=val:
            raise ValueError("Changed prior recipe")
    original.verify()
    x=freeze.frame("history").query("n3>=1").reset_index(drop=True)
    if not x.id.is_unique or len(x)!=47 or x.split.eq("dev").sum()!=25:
        raise ValueError("Unexpected cohort")
    if (x.index_time>=x.t0).any() or (x.cat_end>=x.t0).any() or (x.t1-x.t0!=7*DAY).any():
        raise ValueError("Invalid clock")
    return x


def propose(x):
    rows=x[COLUMNS].reset_index(drop=True)
    if (rows.n3<1).any() or not np.isfinite(rows.to_numpy()).all():
        raise ValueError("Requires complete active rows")
    parts=[rows.climbed4.to_numpy()]
    for j in range(1,N+1):
        agent=import_module(f"chron.r{j:02}")
        v=np.asarray(agent.forecast(rows.copy()),float)
        if v.shape!=(len(rows),) or not np.isfinite(v).all() or (v<0).any() or (v>1).any():
            raise ValueError(f"Invalid output from proposal {j}")
        parts.append(v)
    return np.column_stack(parts)


def logs(y,p):
    u=np.clip(p,score.EPS,1-score.EPS)
    return np.where(y==1,np.log(u),np.log1p(-u))


def choose(z,y):
    """Return the probability weights at one cutoff, plus all historical steps."""
    y=np.asarray(y)
    n,k=z.shape
    if y.shape!=(n,) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid binary training outcomes")
    anchor=np.zeros(k)
    anchor[0]=1.
    mix=anchor.copy()
    steps=[anchor.copy()]
    log=[]
    prior=2./(n+2.)
    for j in range(1,k):
        best=0.
        alpha=0.
        next_mix=mix
        if n>=2 and 0<y.sum()<n:
            current=z@steps[-1]
            for w in GRID:
                trial=(1.-w)*mix
                trial[j]+=w
                p=z@((1.-prior)*trial+prior*anchor)
                d=logs(y,p)-logs(y,current)
                robust=(d.sum()-d.max())/(n-1)
                if (robust>=.0005 and robust>best and ((p-y)**2).sum()<=((current-y)**2).sum()):
                    best,alpha,next_mix=robust,w,trial
        mix=next_mix
        steps.append((1.-prior)*mix+prior*anchor)
        log.append((j,alpha,best))
    steps=np.array(steps)
    if (steps<0).any() or not np.allclose(steps.sum(1),1,atol=1e-12,rtol=0):
        raise ValueError("Invalid mixture")
    return steps,np.array(log)


def at(x,z,y,cutoff):
    mask=(x.t1.to_numpy()+28*DAY)<=cutoff
    w,path=choose(z[mask],y[mask])
    return mask,w,path


def rolling(x,z,y):
    paths=[]
    actions=[]
    records=[]
    weights=[]
    for i,r in enumerate(x.itertuples()):
        used,steps,path=at(x,z,y,r.cat_end)
        if used[i]:
            raise ValueError("Self-training")
        paths.append(steps@z[i])
        actions.append(path[:,1])
        weights.append(steps[-1])
        last=int(x.t1[used].max()+28*DAY) if used.any() else 0
        records.append([r.id,r.cat_end,last,used.sum(),int(y[used].sum()),int((path[:,1]>0).sum())])
    info=pd.DataFrame(records,columns=["id","cat_end","latest_mature","prior_n","prior_hits","accepted"])
    return np.array(paths),np.array(actions),np.array(weights),info


def plan():
    files=[HERE/name for name in ("engine.py","prior.py","PROTOCOL.md","AGENT.md","agents.txt","study.py")]
    if digest(HERE/"PROTOCOL.md")!="943eb576ee4c3afd6665c65a612c51f56247236b103cec539c8f220971c59b9d":
        raise ValueError("Protocol changed")
    x=baseline()
    z=propose(x)
    single=np.vstack([propose(x.iloc[[j]]) for j in range(len(x))])
    np.testing.assert_allclose(z,single,rtol=0,atol=1e-13)
    names=(HERE/"agents.txt").read_text().splitlines()
    rows=[]
    for j in range(1,N+1):
        f=HERE/f"r{j:02}.py"
        files.append(f)
        fn=import_module(f"chron.r{j:02}").forecast
        rows.append(dict(round=j,agent=f"chron{j:02}",family=names[j-1].split(maxsplit=1)[1],
                         formula=(fn.__doc__ or "").strip().splitlines()[0],sha256=digest(f)))
    df=pd.DataFrame(z,columns=["start"]+[f"r{j:02}" for j in range(1,N+1)])
    df.insert(0,"id",x.id)
    for name,table in (("proposals",pd.DataFrame(rows)),("issue_only",df)):
        f=OUT/(name+".csv")
        content=table.to_csv(index=False).encode()
        if f.exists() and f.read_bytes()!=content:
            raise ValueError(f"Refuse to change {f}")
        f.write_bytes(content)
        files.append(f)
    record=dict(rounds=N,old_locks=LOCKS,hashes={str(f.relative_to(ROOT)):digest(f) for f in files})
    path=OUT/"plan.json"
    raw=json.dumps(record,indent=2)+"\n"
    if path.exists() and path.read_text()!=raw:
        raise ValueError("Selection procedure has changed")
    path.write_text(raw)
    print("Plan",digest(path))


def verify():
    plan=json.loads((OUT/"plan.json").read_text())
    for name,d in plan["hashes"].items():
        if digest(ROOT/name)!=d:
            raise ValueError(f"Plan changed: {name}")
    return plan


if __name__=="__main__":
    plan()
