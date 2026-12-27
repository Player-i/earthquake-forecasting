"""Reproduce old predictions and freeze the date-eligible diagnostic before scoring."""
from hashlib import sha256
from pathlib import Path
import json
import pandas as pd
from chron import refresh, engine, future
from m4 import freeze
from m4binary import refresh as old
from oaf import score, uncertainty

OUT = engine.ROOT / "results" / "independent"
AK = "aka2026ukynnb"
PLAN = Path(__file__).with_name("PLAN.md")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def store(path, raw):
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    require(path.read_bytes() == raw, "Changed " + str(path))


def dumps(doc):
    return (json.dumps(doc, allow_nan=False, indent=2) + "\n").encode()


def bind(data):
    refresh.bind()
    pair, pp = refresh.frozen()
    spec, locks = future.recipe()
    issue = pair[0]
    require(issue.id == AK and issue.cat_end < spec["earliest_cutoff_ms"], "Wrong clock")
    ali = old.version_aliases(data, pair)[0]
    x = engine.baseline()
    test = freeze.frame("autumn").query("id == @AK").reset_index(drop=True)
    together = pd.concat([x, test], ignore_index=True)
    groups = uncertainty.components(together)
    require(len(test)==1 and groups[-1] not in groups[:-1] and not set(x.id)&ali,
            "Training overlap")
    use, weights, _ = engine.at(x, engine.propose(x), score.outcomes(x)[:,1], issue.cat_end)
    require(use.sum() == issue.training_n == 45, "Eligibility drift")
    z = engine.propose(test)[0]
    p = {key: float(pred[0,1]) for key, pred in zip(refresh.MODELS,pp,strict=True)}
    p.update(SCEDC30=float(z[0]), dated_replay=float(z @ weights[-1]))
    doc = dict(vid=issue.vid, aliases=sorted(ali), start=issue.t0, end=issue.t1,
               cat_end=issue.cat_end, training_n=int(use.sum()),
               last_training_available=int((x.t1[use]+28*engine.DAY).max()),
               n3=issue.n3, reg_lat=issue.reg_lat, reg_lon=issue.reg_lon, radius=issue.radius,
               min_depth=issue.min_depth, max_depth=issue.max_depth, models=p,
               dated_weights={k:float(w) for k,w in zip(spec["feature_order"],weights[-1],strict=True) if w},
               excluded_final_cutoff=spec["earliest_cutoff_ms"], earlier_locks=locks,
               plan_sha256=engine.digest(PLAN), code_sha256=engine.digest(Path(__file__)),
               prior_forecasts_sha256=refresh.FORECAST_SHA256)
    raw = dumps(doc)
    store(OUT / "frozen.json", raw)
    print(sha256(raw).hexdigest(), p)
    return doc


if __name__ == "__main__":
    import sys
    bind(Path(sys.argv[1]))
