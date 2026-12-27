"""Register or score one new weekly M4+ cohort offline. See FUTURE.md."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from m4binary import external as ext
from oaf import forecast, panel, uncertainty
from . import engine

WEIGHTS = "d496ed7f011d7c9b77df0216afec47611a7277012be480b0b2c4a7dd7bf6de2b"


def recipe():
    raw = (engine.OUT / "weights.json").read_bytes()
    if sha256(raw).hexdigest() != WEIGHTS:
        raise ValueError("Changed chron weights")
    spec = json.loads(raw)
    if engine.digest(engine.OUT / "plan.json") != spec["plan_sha256"]:
        raise ValueError("Changed chron plan")
    plan = engine.verify()
    _, _, locks = ext.recipes()
    if (plan["old_locks"] != dict(m4=locks["original_sha256"], m4binary=locks["binary_sha256"])
            or spec["feature_order"] != ["start"] + [f"r{i:02}" for i in range(1, engine.N+1)]):
        raise ValueError("Changed dependencies or proposal order")
    locks.update(weights_sha256=WEIGHTS, plan_sha256=spec["plan_sha256"],
                 future_sha256=engine.digest(Path(__file__)),
                 versions_sha256=panel.PINS["versions_qc.csv.gz"])
    return spec, locks


def register(data, issues, releases, dest, workers=1):
    if workers < 1 or dest.exists():
        raise ValueError("Use a positive worker count and new output path")
    spec, locks = recipe()
    x, issues_hash = forecast.issues(issues)
    r, releases_hash = ext.read_csv(releases, ext.RELEASE)
    cutoff = pd.DataFrame({"eligible_ms": [spec["earliest_cutoff_ms"]]})
    x = ext.register(x, r, data, cutoff)

    from oaf import transfer
    checkpoints = [transfer.CACHE / f"model_{t}_30.pkl" for t in (3, 4)]
    hashes = {p.name: engine.digest(p) for p in checkpoints}
    a = x.loc[x.active, forecast.ISSUE]
    inputs = ext.match(a, transfer.run(a, workers=min(workers, len(a))), ["id"])
    ext.validate(ext.pair(inputs, "climbed"), len(a))
    z = engine.propose(inputs)
    predictions = pd.DataFrame(dict(id=inputs.id, SCEDC30=z[:, 0], chron=z @ spec["weights"],
                                    proposal_min=z.min(axis=1), proposal_max=z.max(axis=1)))
    # All releases must subsequently be matched, including inactive rows.
    records = x.to_dict("records")
    by_id = predictions.set_index("id").to_dict("index")
    for row in records:
        if row["active"]:
            row.update(by_id[row["id"]])
    return ext.write_json(dest, dict(**locks, checkpoints_sha256=hashes, issues_sha256=issues_hash,
                                     releases_sha256=releases_hash, frozen_ms=ext.now_ms(),
                                     issues=records))


def score(frozen, checksum, controls, labels, dest):
    raw = frozen.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("Changed registration digest")
    doc = json.loads(raw)
    report = evaluate(doc, checksum, controls, labels)
    ext.write_json(dest, report)
    return report


def evaluate(doc, checksum, controls, labels, *, freeze_times=None):
    """Shared verification after validating the forecast document(s)."""
    spec, locks = recipe()
    if any(doc.get(k) != v for k, v in locks.items()):
        raise ValueError("Changed model locks")
    x = pd.DataFrame(doc["issues"])
    if (not x.id.is_unique or not x.active.eq(x.n3.ge(1)).all() or not x.active.any()
            or not x.cat_end.ge(spec["earliest_cutoff_ms"]).all()):
        raise ValueError("Invalid frozen cohort")
    c, control_hash = ext.read_csv(controls, ext.CONTROL)
    l, label_hash = ext.read_csv(labels, ext.LABEL)
    x = ext.match(ext.match(x, c, ext.KEY + ["forecast_sha256"]), l, ext.KEY)
    ext.validate(ext.pair(x, "p"), len(x))
    ok = (x.kind.eq("issued") & x.label.eq("1 Week") & x.complete.eq(1)
          & x.verified.eq(1) & x.aliases_excluded.eq(1) & x.cutoff.eq(3.95)
          & x.y4.isin([0, 1]) & x.extract_ms.mod(1).eq(0)
          & x.extract_ms.le(ext.now_ms()) & x.extract_ms.ge(x.t1 + 4*panel.WEEK))
    if not ok.all():
        raise ValueError("Invalid issued comparator or immature/incomplete verification")
    a = x[x.active]
    groups = uncertainty.components(a)
    y, u = a.y4.to_numpy(int), a.p4.to_numpy(float)
    times = doc["frozen_ms"] if freeze_times is None else a.id.map(freeze_times)
    report = dict(**locks, frozen_sha256=checksum, controls_sha256=control_hash,
                  labels_sha256=label_hash, n_registered=len(x), n_active=len(a),
                  active_frozen_before_start=int(a.t0.gt(times).sum()),
                  groups=len(np.unique(groups)), hits=int(y.sum()),
                  ceiling=float(np.exp(-engine.logs(y, u).mean())))
    best = np.where(y, a.proposal_max, a.proposal_min)
    for name, p in dict(USGS=u, SCEDC30=a.SCEDC30.to_numpy(), chron=a.chron.to_numpy(),
                        oracle_bound=best).items():
        if not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Invalid probability")
        loss = -engine.logs(y, p)
        report[name] = dict(**ext.compare(p, u, y, groups), worst_nll=float(loss.max()),
                            under_01=int((p < .01).sum()), over_99=int((p > .99).sum()),
                            under_05_observed=int((np.exp(-loss) < .05).sum()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    f = subs.add_parser("register")
    for name in ("data", "issues", "releases", "dest"):
        f.add_argument(name, type=Path)
    f.add_argument("--workers", type=int, default=1)
    s = subs.add_parser("score")
    for name in ("frozen", "checksum", "controls", "labels", "dest"):
        s.add_argument(name, type=str if name == "checksum" else Path)
    args = vars(parser.parse_args())
    if args.pop("command") == "register":
        print("Frozen SHA-256", register(**args))
    else:
        print(json.dumps(score(**args), indent=2))


if __name__ == "__main__":
    main()
