"""Re-verify both frozen recipes on the same two active autumn issues only.

python -m chron.refresh --freeze
python -m chron.refresh DATA NEW_OUTPUT [--targets DIRECTORY]

DATA is the pinned V5.23 archive. Supply both EVENT.targets responses for
offline use, or omit --targets to query USGS. This is a retrospective check
on a different ComCat vintage. Never append it to a new verification panel.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from m4 import freeze
from m4binary import lock, refresh as original, search
from oaf import panel, score
from results.m4 import check_autumn as replay
from results.m4.check_autumn import require

LOCKS = {
    "m4": "9dbd4bbb910e47d00bc93dc5899e348359689e0b1fd077ef89e7532474821ba5",
    "m4binary": "7cf6fb59df61cd414d850ced194048edc83e5ed1fcc93408a93f433cfd038002",
}
ISSUES = ["aka2026ukynnb/1792235834421", "ci41572064/1793903858674"]
FORECAST = panel.ROOT / "results/chron/autumn.json"
FORECAST_SHA256 = "d6b2e01b4f84ba7190e4d33d2490efdbde458f467ed64747a3d7e0ac9101993d"
MODELS = ["round29_selected", "round25_binary"]
FIELDS = ["id", "update", "cat_end", "t0", "t1", "index_time", "n3", "n4",
          "reg_lat", "reg_lon", "radius", "min_depth", "max_depth"]


def verified_issues():
    for name, expected in LOCKS.items():
        require(search.digest(panel.ROOT / "results" / name / "lock.json") == expected,
                f"Changed {name} lock")
    recipe = lock.verify()
    rows = replay.active_issues().reset_index(drop=True)
    require(rows.vid.tolist() == ISSUES, "Unexpected active autumn releases")
    return rows, recipe["weights"]


def predictions():
    """Reproduce the two candidate pairs using only locked, issue-time inputs."""
    rows, weights = verified_issues()
    x = freeze.frame("autumn")
    x = x[x.n3 >= 1].sort_values("t0").reset_index(drop=True)
    require(x[FIELDS].equals(rows[FIELDS]), "Mismatched prediction inputs")
    prior = score.pair(rows, "selected")
    score.validate(prior, 2)
    binary = search.predict(x, prior, weights)
    records = rows[["vid", *FIELDS, "selected3", "selected4"]].copy()
    records[["binary3", "binary4"]] = binary
    doc = dict(lock_sha256=LOCKS, models=MODELS, issues=records.to_dict("records"))
    return (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()


def bind():
    content = predictions()
    require(sha256(content).hexdigest() == FORECAST_SHA256, "Changed autumn forecasts")
    FORECAST.parent.mkdir(parents=True, exist_ok=True)
    if not FORECAST.exists():
        with FORECAST.open("xb") as f:
            f.write(content)
    require(FORECAST.read_bytes() == content, "Refuse to replace frozen forecasts")


def frozen():
    rows, _ = verified_issues()
    raw = FORECAST.read_bytes()
    require(sha256(raw).hexdigest() == FORECAST_SHA256, "Changed autumn forecasts")
    doc = json.loads(raw)
    f = pd.DataFrame(doc["issues"])
    keys = ["vid", *FIELDS, "selected3", "selected4"]
    require(doc["lock_sha256"] == LOCKS and doc["models"] == MODELS
            and f[keys].equals(rows[keys]),
            "Mismatched autumn freeze")
    forecasts = [score.pair(f, key) for key in ("selected", "binary")]
    for p in forecasts:
        score.validate(p, 2)
    return list(rows.itertuples()), forecasts


def validated_pair(data, pair, targets):
    aliases = original.version_aliases(data, pair)
    files, provenance, outcomes = {}, [], []
    for r, excluded in zip(pair, aliases, strict=True):
        name, query = f"{r.id}.targets", original.url(r)
        raw = original.download(query) if targets is None else (targets / name).read_bytes()
        digest = sha256(raw).hexdigest()
        require(digest != r.labels_sha256, "Original V5.24 response requires the replay checker")
        payload = json.loads(raw)
        # Same padded query, maturity, count, ID, volume and half-open week checks.
        outcomes.append(replay.targets(payload, r, excluded, original.bounds(r)))
        meta = payload["metadata"]
        url = urlsplit(meta["url"])
        require(url.scheme == "https" and url.netloc == "earthquake.usgs.gov" and not url.fragment,
                "Expected an official HTTPS FDSN response")
        generated = meta["generated"]
        require(generated <= datetime.now(timezone.utc).timestamp()*1000, "Future catalog time")
        provenance.append(dict(vid=r.vid, file=name, query=query, sha256=digest,
                               generated_utc=original.utc(generated),
                               mature_from_utc=original.utc(r.t1 + 4*panel.WEEK)))
        files[name] = raw
    return files, provenance, np.array(outcomes)


def refresh(data, output, targets=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    pair, forecasts = frozen()
    files, responses, y = validated_pair(data, pair, targets)
    # No controls before both records pass. Both recipes use identical paired data.
    ref = original.reference(data, pair)
    dates = [r["generated_utc"] for r in responses]
    result = pd.concat([original.aggregate(p, ref, y, dates).assign(model=model)
                        for model, p in zip(MODELS, forecasts, strict=True)], ignore_index=True)
    scores = result.to_csv(index=False).encode()
    manifest = dict(vintage=original.VINTAGE, checked_utc=datetime.now(timezone.utc).isoformat(),
                    mode="online" if targets is None else "offline",
                    lock_sha256=LOCKS, forecasts_sha256=FORECAST_SHA256,
                    archive_sha256={k: panel.PINS[k] for k in (original.VERSIONS, original.ISSUED)},
                    responses=responses, scores_sha256=sha256(scores).hexdigest())
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["scores.csv"] = scores
    # Publish the aggregate last, without ever replacing an existing file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        for name, raw in files.items():
            (Path(folder) / name).write_bytes(raw)
        output.mkdir()
        for name in files:
            os.link(Path(folder) / name, output / name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="only bind or verify the forecasts")
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--targets", type=Path, help="offline directory with both EVENT.targets files")
    args = parser.parse_args()
    try:
        if args.freeze:
            if args.data or args.output or args.targets:
                parser.error("--freeze takes no other arguments")
            bind()
            print(FORECAST, FORECAST_SHA256)
        else:
            if not args.data or not args.output:
                parser.error("DATA and NEW_OUTPUT are required for verification")
            print(refresh(args.data, args.output, args.targets).to_string(index=False))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError) as error:
        parser.exit(1, f"No new score published. {error}\n")
