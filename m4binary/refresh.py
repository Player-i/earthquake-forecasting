"""Re-verify only the two frozen autumn round-29 forecasts on a new ComCat vintage.

python -m m4binary.refresh DATA NEW_OUTPUT [--targets DIRECTORY]

DATA contains the pinned OAF archive tables. Without --targets, query the USGS
FDSN service. For offline use, supply the directory containing both raw
EVENT.targets GeoJSON responses. For an exact V5.24 replay use
results.m4.check_autumn instead. Never pool these two cases with a new panel.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import numpy as np
import pandas as pd

from oaf import panel, score
from results.m4 import check_autumn as replay
from results.m4.check_autumn import require

LOCK = "9dbd4bbb910e47d00bc93dc5899e348359689e0b1fd077ef89e7532474821ba5"
SERVICE = "https://earthquake.usgs.gov/fdsnws/event/1/query"
VERSIONS = "versions_qc.csv.gz"
ISSUED = "scored.csv.gz"
VINTAGE = "ComCat re-verification, distinct from V5.24 replay"


def version_aliases(data, pair):
    fields = ["vid", "event", "source", "code", "update_time", "ms_time", "creation_time",
              "cat_end", "reg_lat", "reg_lon", "reg_radius", "min_depth", "max_depth",
              "ms_id", "ms_ids", "all_ids"]
    versions = panel.table(data, VERSIONS, fields)
    aliases = []
    for r in pair:
        v, = versions[versions.vid == r.vid].itertuples()
        require(v.event == r.id and v.code == r.code and v.source == "us"
                and v.update_time == r.update <= r.index_time < r.t0
                and r.vid == f"{r.id}/{r.update}" and v.ms_time == r.ms_time
                and v.creation_time == r.creation_time == v.cat_end == r.cat_end
                == r.ms_time + 2*panel.DAY <= r.update and r.eligible_ms <= r.cat_end
                and r.t0 == (r.cat_end//replay.HOUR + 1)*replay.HOUR
                and r.t1 == r.t0 + panel.WEEK, "Unmatched autumn issue")
        require(bounds(r) == (v.reg_lat, v.reg_lon, v.reg_radius, v.min_depth, v.max_depth),
                "Unmatched autumn region")
        issued, all_ids = json.loads(v.ms_ids), json.loads(v.all_ids)
        require(isinstance(issued, list) and isinstance(all_ids, list)
                and all(isinstance(a, str) and a.strip() for a in issued + all_ids)
                and r.id in all_ids and v.ms_id in issued and set(issued).intersection(all_ids)
                and r.code in issued + all_ids, "Unmatched mainshock aliases")
        aliases.append(set(issued + all_ids))
    require(aliases[0].isdisjoint(aliases[1]), "Shared mainshock alias")
    return aliases


def reference(data, pair):
    # The archived verification was immature. Project out every outcome field.
    fields = ["vid", "event", "update_time", "kind", "label", "above_main",
              "mag", "t0", "t1", "prob"]
    w = panel.table(data, ISSUED, fields)
    w = w[w.kind.eq("issued") & w.label.eq("1 Week") & w.above_main.eq(False)
          & w.mag.isin([3, 4]) & w.vid.isin([r.vid for r in pair])]
    ref = []
    for r in pair:
        a = w[w.vid == r.vid].sort_values("mag")
        require(a.mag.tolist() == [3, 4] and a.event.eq(r.id).all()
                and a.update_time.eq(r.update).all() and a.t0.eq(r.t0).all()
                and a.t1.eq(r.t1).all(), "Unmatched issued weekly pair")
        ref.append(a.prob.to_numpy(float))
    return np.array(ref)


def bounds(r):
    return r.reg_lat, r.reg_lon, r.radius, r.min_depth, r.max_depth


def url(r):
    return SERVICE + "?" + urlencode(dict(
        format="geojson", starttime=replay.iso(r.t0), endtime=replay.iso(r.t1),
        latitude=round(r.reg_lat, 6), longitude=round(r.reg_lon, 6),
        maxradiuskm=round(1.02*r.radius + 2, 3), minmagnitude=2.95,
        eventtype="earthquake", orderby="time-asc"))


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(query):
    with build_opener(NoRedirects()).open(query, timeout=60) as response:
        require(response.status == 200 and response.url == query, "Unexpected FDSN response")
        return response.read()


def utc(ms):
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat(timespec="milliseconds").replace("+00:00", "Z")


def aggregate(p, ref, y, dates):
    lp, br = score.scores(p, y)
    base, br0 = score.scores(ref, y)
    delta = lp - base
    return pd.DataFrame(dict(
        vintage=VINTAGE, first_generated_utc=min(dates), last_generated_utc=max(dates),
        panel="autumn", stratum="active", model="round29_selected", target=["joint", "M3", "M4"],
        n=len(y), hits3=y[:, 0].sum(), hits4=y[:, 1].sum(), expected4=p[:, 1].sum(),
        usgs_expected4=ref[:, 1].sum(), logscore=lp.mean(axis=0), usgs_logscore=base.mean(axis=0),
        gain=np.exp(delta.mean(axis=0)), nats=delta.sum(axis=0), ceiling=np.exp(-base.mean(axis=0)),
        brier=br.mean(axis=0), usgs_brier=br0.mean(axis=0)))


def refresh(data, output, targets=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    require(sha256((replay.freeze.OUT / "lock.json").read_bytes()).hexdigest() == LOCK,
            "Expected the original round-29 lock")
    rows = replay.active_issues()
    pair = list(rows.itertuples())
    aliases = version_aliases(data, pair)
    files, provenance, outcomes = {}, [], []
    for r, excluded in zip(pair, aliases, strict=True):
        name, query = f"{r.id}.targets", url(r)
        raw = download(query) if targets is None else (targets / name).read_bytes()
        digest = sha256(raw).hexdigest()
        require(digest != r.labels_sha256, "Original V5.24 response requires the replay checker")
        payload = json.loads(raw)
        # The replay validator checks the exact padded query, maturity, completeness,
        # duplicate IDs and coordinates, then applies the original OAF volume and week.
        result = replay.targets(payload, r, excluded, bounds(r))
        meta = payload["metadata"]
        parsed = urlsplit(meta["url"])
        require(parsed.scheme == "https" and parsed.netloc == "earthquake.usgs.gov"
                and not parsed.fragment, "Expected an official HTTPS FDSN response")
        generated = meta["generated"]
        require(generated <= datetime.now(timezone.utc).timestamp()*1000, "Future catalog time")
        outcomes.append(result)
        provenance.append(dict(vid=r.vid, file=name, query=query, sha256=digest,
                               generated_utc=utc(generated), mature_from_utc=utc(r.t1 + 4*panel.WEEK)))
        files[name] = raw
    # Only open issued probabilities once both responses pass validation.
    result = aggregate(score.pair(rows, "selected"), reference(data, pair), np.array(outcomes),
                       [p["generated_utc"] for p in provenance])
    scores = result.to_csv(index=False).encode()
    manifest = dict(vintage=VINTAGE, checked_utc=datetime.now(timezone.utc).isoformat(),
                    mode="online" if targets is None else "offline", lock_sha256=LOCK,
                    archive_sha256={k: panel.PINS[k] for k in (VERSIONS, ISSUED)},
                    responses=provenance, scores_sha256=sha256(scores).hexdigest())
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    files["scores.csv"] = scores
    # Publish complete files without replacement, putting the aggregate last.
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
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", type=Path, help="offline directory with both EVENT.targets files")
    args = parser.parse_args()
    try:
        print(refresh(args.data, args.output, args.targets).to_string(index=False))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError) as error:
        parser.exit(1, f"No new score published. {error}\n")
