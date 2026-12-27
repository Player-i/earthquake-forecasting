"""Prospective calendar, pre-start forecasts and a complete-panel check.

The operator must supply independent timestamp receipts and a separately
ascertained complete issue inventory. See FUTURE.md for assumptions.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import engine, future
from m4binary import external as ext
from oaf import forecast, transfer

PRED = ("SCEDC30", "chron", "proposal_min", "proposal_max")
AFTER_RESERVED_WINDOW = 1806537600000  # 2027-04-01 00:00 UTC


def pins():
    _, locks = future.recipe()
    return dict(**locks, prospective_sha256=engine.digest(Path(__file__)),
                code_sha256={p.name: engine.digest(p) for p in map(Path, (
                    forecast.__file__, transfer.__file__, ext.reservations.__file__,
                    future.uncertainty.__file__))},
                checkpoints_sha256={p.name: engine.digest(p) for p in
                    (transfer.CACHE / f"model_{m}_30.pkl" for m in (3, 4))})


def begin(start_ms, end_ms, plan):
    """Fix one calendar window before its first possible launch."""
    locks = pins()
    now = ext.now_ms()
    if not (type(start_ms) is type(end_ms) is int and
            max(now + 1, AFTER_RESERVED_WINDOW) <= start_ms < end_ms):
        raise ValueError("Require a future calendar after existing reservations")
    return ext.write_json(plan, dict(locks=locks, opened_ms=now, start_ms=start_ms,
                          end_ms=end_ms, target_ratio=1.5, verification_delay_days=28,
                          primary="All active first eligible releases by weekly start time"))


def load(plan, digest):
    raw = plan.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Changed calendar plan")
    spec = json.loads(raw)
    if spec["locks"] != pins() or not (spec["opened_ms"] <= ext.now_ms()
            and spec["opened_ms"] < spec["start_ms"] < spec["end_ms"]):
        raise ValueError("Changed model, code or invalid calendar clock")
    return spec


def build(data, issues, releases):
    # Stage the usual offline registration. Only checked forecasts persist.
    with TemporaryDirectory() as d:
        tmp = Path(d) / "batch.json"
        future.register(data, issues, releases, tmp, workers=1)
        return json.loads(tmp.read_bytes())


def issue(plan, digest, data, issues, releases, directory):
    spec = load(plan, digest)
    x, _ = forecast.issues(issues)
    if len(x) != 1 or x.n3.iat[0] < 1 or not (
            spec["start_ms"] <= x.t0.iat[0] < spec["end_ms"]
            and x.index_time.iat[0] <= ext.now_ms() < x.t0.iat[0]):
        raise ValueError("Require one active, public, pre-start issue in the calendar")
    doc = build(data, issues, releases)
    row, = doc["issues"]
    now = ext.now_ms()
    if not (spec["opened_ms"] <= row["index_time"] <= doc["frozen_ms"] <= now < row["t0"]
            and spec["start_ms"] <= row["t0"] < spec["end_ms"]
            and doc["checkpoints_sha256"] == spec["locks"]["checkpoints_sha256"]):
        raise ValueError("Forecast missed deadline or changed during execution")
    return ext.write_json(directory / (row["id"] + ".json"), dict(calendar_sha256=digest, **doc))


def close(plan, digest, data, issues, releases, directory, receipts, controls, labels, dest):
    spec = load(plan, digest)
    if ext.now_ms() < spec["end_ms"] + 35*engine.DAY:
        raise ValueError("Wait until the entire calendar can be verified")
    # Regenerate before reading either verification file. Compare every
    # release and score the pre-start predictions, not the regenerations.
    doc = build(data, issues, releases)
    active = {r["id"] for r in doc["issues"] if r["active"]}
    if (not all(spec["start_ms"] <= r["t0"] < spec["end_ms"] for r in doc["issues"])
            or {p.name for p in directory.glob("*.json")} != {key+".json" for key in active}):
        raise ValueError("Invalid calendar or unmatched active registrations")
    raw = receipts.read_bytes()
    table = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    if (set(table) != {"id", "sha256", "attested_ms"} or not table.id.is_unique
            or set(table.id) != active or not table.attested_ms.str.fullmatch(r"[0-9]+").all()):
        raise ValueError("Require one timestamp receipt per active ID")
    rec = table.set_index("id").to_dict("index")
    times = {}
    for expected in doc["issues"]:
        if not expected["active"]:
            continue
        key = expected["id"]
        blob = (directory / (key + ".json")).read_bytes()
        if sha256(blob).hexdigest() != rec[key]["sha256"]:
            raise ValueError("Unmatched receipt digest")
        signed = json.loads(blob)
        t = signed["frozen_ms"]
        if not (signed["calendar_sha256"] == digest and
                all(signed.get(k) == doc.get(k) == v for k, v in spec["locks"].items()
                    if k not in {"prospective_sha256", "code_sha256"}) and
                spec["opened_ms"] <= expected["index_time"] <= t <=
                int(rec[key]["attested_ms"]) < expected["t0"]):
            raise ValueError("Mismatched or late time receipt")
        original, = signed["issues"]
        if (set(original) != set(expected)
                or any(expected[k] != original[k] for k in expected if k not in PRED)
                or not np.allclose([original[k] for k in PRED], [expected[k] for k in PRED],
                                   atol=1e-12, rtol=0)):
            raise ValueError("Pre-start release or forecast differs from the full inventory")
        expected.update(original)
        times[key] = t
    report = future.evaluate(doc, sha256(raw).hexdigest(), controls, labels, freeze_times=times)
    report.update(calendar_sha256=digest, receipts_sha256=report.pop("frozen_sha256"),
                  issues_sha256=doc["issues_sha256"], releases_sha256=doc["releases_sha256"],
                  start_ms=spec["start_ms"], end_ms=spec["end_ms"], target_ratio=spec["target_ratio"],
                  timing="User-supplied attestations. Verify against independent timestamp records.")
    ext.write_json(dest, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prefix = "plan digest data issues releases directory"
    for fn, fields in [(begin, "start_ms end_ms plan"), (issue, prefix),
                       (close, prefix + " receipts controls labels dest")]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for field in fields.split():
            p.add_argument(field, type=(str if field == "digest" else
                                        int if field.endswith("_ms") else Path))
    args = vars(parser.parse_args())
    result = args.pop("fn")(**args)
    print(json.dumps(result, indent=2) if isinstance(result, dict) else result)


if __name__ == "__main__":
    main()
