"""Freeze a new panel offline, then score the complete registered cohort.

See EXTERNAL.md for CSV contracts and external verification assumptions.
No input to freeze contains comparator probabilities or outcome labels.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from m4 import freeze as original, panels
from oaf import forecast, panel, uncertainty
from oaf.score import pair, validate
from . import search, reservations

CELL = "t0 t1 reg_lat reg_lon radius min_depth max_depth".split()
KEY = ["id", "vid", *CELL]
RELEASE = ("id vid source code update index_time t0 forecast_sha256 data_sha256 "
           "aliases first_verified").split()
CONTROL = KEY + "forecast_sha256 kind label p3 p4".split()
LABEL = KEY + "extract_ms comcat_sha256 complete verified aliases_excluded cutoff y4".split()
STRINGS = {"id", "vid", "source", "code", "aliases", "kind", "label",
           "forecast_sha256", "data_sha256", "comcat_sha256"}


def now_ms():
    return time.time_ns() // 1_000_000


def recipes():
    from .lock import verify
    raw = (original.OUT / "lock.json").read_bytes()
    if sha256(raw).hexdigest() != search.SOURCE:
        raise ValueError("Unrecognized round-29 model")
    binary = verify()  # Also verifies the full original recipe and its dependencies.
    locks = dict(original_sha256=search.SOURCE,
                 binary_sha256=search.digest(search.OUT / "lock.json"),
                 external_sha256=search.digest(Path(__file__)))
    return json.loads(raw)["weights"], binary["weights"], locks


def previous(data):
    """Cover all known aliases and the 199 historical cells, including embargo."""
    m = pd.concat([panels.manifest(s)[1] for s in ("prior", "late", "autumn")])
    v = panel.table(data, "versions_qc.csv.gz", panels.KEYS + [
        "ms_id", "ms_ids", "all_ids", "reg_lat", "reg_lon", "reg_radius"])
    seen = set(m.event) | set(m.code) | set(v.event) | set(v.code) | set(v.ms_id.dropna())
    for key in ("ms_ids", "all_ids"):
        for ids in v[key].dropna().unique():
            seen.update(json.loads(ids))
    old = m[m.status == "ok"].merge(v, on=panels.KEYS, validate="one_to_one")
    if old.groupby("split").size().to_dict() != dict(prior=162, late=26, autumn=11):
        raise ValueError("Historical target coverage changed")
    old["t1"] = old.t0 + panel.WEEK
    return {name.casefold() for name in seen}, old.rename(columns={"reg_radius": "radius"})


def read_csv(path, fields):
    raw = path.read_bytes()
    a = pd.read_csv(BytesIO(raw), float_precision="round_trip", keep_default_na=False,
                    dtype={k: str if k in STRINGS else float for k in fields})
    numeric = [k for k in fields if k not in STRINGS]
    if (set(a) != set(fields) or not a.index.equals(pd.RangeIndex(len(a)))
            or not a.id.is_unique or not np.isfinite(a[numeric]).all().all()):
        raise ValueError(f"Invalid columns, values or duplicate IDs in {path}")
    for field in fields:
        if field.endswith("_sha256") and not a[field].str.fullmatch("[0-9a-f]{64}").all():
            raise ValueError(f"Invalid {field} in {path}")
    return a, sha256(raw).hexdigest()


def match(x, table, keys):
    merged = x.merge(table, on=keys, validate="one_to_one")
    if len(merged) != len(x) or len(merged) != len(table):
        raise ValueError("Require an exact match to every registered issue")
    return merged


def register(x, releases, data, path):
    x = match(x, releases, ["id", "update", "t0", "index_time"])
    ok = (x.source.eq("us") & x.first_verified.eq(1)
          & x.vid.eq(x.id + "/" + x["update"].astype(str))
          & x.cat_end.ge(path.eligible_ms.max()) & x.index_time.le(now_ms())
          & x.age.between(1, 7) & x.lon.between(-180, 180) & x.reg_lon.between(-180, 180))
    if not ok.all():
        raise ValueError("Require verified new first releases after development")
    reservations.exclude(x.t0,{k.casefold() for field in x.aliases for k in field.split()})
    seen, old = previous(data)
    for r in x.itertuples():
        names = r.aliases.split()
        if (r.id not in names or r.code not in names
                or any(not re.fullmatch("[A-Za-z0-9_-]+", s) for s in names)):
            raise ValueError("Aliases must include both event ID and product code")
        aliases = {name.casefold() for name in names}
        if not seen.isdisjoint(aliases):
            raise ValueError(f"Reused mainshock or alias for {r.id}")
        seen.update(aliases)
    # Both schemas fix depth to [-5,700]. Thus space-time overlap suffices.
    groups = uncertainty.components(pd.concat([old, x], ignore_index=True))
    if set(groups[:len(old)]).intersection(groups[len(old):]):
        raise ValueError("New target overlaps an old weekly forecast cell")
    x["active"] = x.n3.ge(1)
    if not x.active.any():
        raise ValueError("No active sequences")
    return x.sort_values(["t0", "id"]).reset_index(drop=True)


def write_json(dest, payload):
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    with dest.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def freeze(data, issues, releases, dest, workers=1):
    if workers < 1 or dest.exists():
        raise ValueError("Use a positive worker count and new output path")
    weights, binary, locks = recipes()
    x, issue_hash = forecast.issues(issues)
    r, release_hash = read_csv(releases, RELEASE)
    path = original.read("parameters")
    x = register(x, r, data, path)
    from oaf.transfer import run
    base = run(x[forecast.ISSUE], workers=min(workers, len(x)))
    inputs = match(x[forecast.ISSUE], base, ["id"])
    pred = original.forecasts(inputs, path, weights)
    start = pair(pred, "selected")
    x[["original3", "original4"]] = start
    x[["binary3", "binary4"]] = search.predict(inputs, start, binary)
    payload = dict(**locks, issues_sha256=issue_hash, releases_sha256=release_hash,
                   versions_sha256=panel.PINS["versions_qc.csv.gz"],
                   frozen_ms=now_ms(), issues=x.to_dict("records"))
    return write_json(dest, payload)


def compare(p, u, y, groups):
    ref = search.logscore(u, y)
    delta = search.logscore(p, y) - ref
    n_groups = len(np.unique(groups))
    gain = float(np.exp(delta.mean()))
    return dict(gain=gain, change_percent=100*(gain-1), mean_nats=float(delta.mean()),
                gain_ci95=uncertainty.ci(delta, groups) if n_groups > 1 else None,
                nats_hits=float(delta[y == 1].sum()), nats_misses=float(delta[y == 0].sum()),
                brier=float(np.mean((p-y)**2)), expected=float(p.sum()))


def score(frozen, checksum, controls, labels, dest):
    raw = frozen.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("Frozen registration digest changed")
    doc = json.loads(raw)
    _, _, locks = recipes()
    if any(doc[k] != value for k, value in locks.items()):
        raise ValueError("Registration used different model locks")
    x = pd.DataFrame(doc["issues"])
    if not x.id.is_unique or not x.active.eq(x.n3.ge(1)).all() or not x.active.any():
        raise ValueError("Invalid active panel")
    controls, control_hash = read_csv(controls, CONTROL)
    labels, label_hash = read_csv(labels, LABEL)
    x = match(x, controls, KEY + ["forecast_sha256"])
    x = match(x, labels, KEY)
    for name in ("original", "binary", "p"):
        validate(pair(x, name), len(x))
    ok = (x.kind.eq("issued") & x.label.eq("1 Week")
          & x.complete.eq(1) & x.verified.eq(1) & x.aliases_excluded.eq(1)
          & x.cutoff.eq(3.95) & x.y4.isin([0, 1])
          & x.extract_ms.mod(1).eq(0) & x.extract_ms.le(now_ms())
          & x.extract_ms.ge(x.t1 + 4*panel.WEEK))
    if not ok.all():
        raise ValueError("Invalid issued comparator or immature/incomplete verification")
    a = x[x.active]
    groups = uncertainty.components(a)
    y, u = a.y4.to_numpy(int), a.p4.to_numpy(float)
    result = dict(**locks, frozen_sha256=checksum, controls_sha256=control_hash,
                  labels_sha256=label_hash, n_registered=len(x), n_active=len(a),
                  active_frozen_before_start=int(a.t0.gt(doc["frozen_ms"]).sum()),
                  groups=len(np.unique(groups)), hits=int(y.sum()),
                  usgs_expected=float(u.sum()), usgs_brier=float(np.mean((u-y)**2)),
                  original=compare(a.original4.to_numpy(), u, y, groups),
                  binary=compare(a.binary4.to_numpy(), u, y, groups))
    write_json(dest, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    f = subs.add_parser("freeze")
    for name in ("data", "issues", "releases", "dest"):
        f.add_argument(name, type=Path)
    f.add_argument("--workers", type=int, default=1)
    s = subs.add_parser("score")
    for name in ("frozen", "checksum", "controls", "labels", "dest"):
        s.add_argument(name, type=str if name == "checksum" else Path)
    args = vars(parser.parse_args())
    if args.pop("command") == "freeze":
        print("Frozen SHA-256", freeze(**args))
    else:
        print(json.dumps(score(**args), indent=2))


if __name__ == "__main__":
    main()
