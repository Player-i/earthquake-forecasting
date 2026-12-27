"""Verify archived USGS day-one observations before the later issue cutoff.

Run python -m crossfield.history SOURCEDIR. SOURCEDIR/early.json lists the
path, sha256 and bytes of each archived file saved by basename in first/.
Optionally pass --manifest FILE [FILE ...] to check the subset against the
full manifest (concatenate the parts in order). Archive source is
tjnewton/llm-aftershock-forecast@8417592480cfe9dcf6aa5100a1ca912175d280f4.
Only the prior observations and release metadata enter the audit. The later
snapshot's event aliases identify products, never the preferred origin.
"""
import argparse
from base64 import b64encode
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
MANIFEST = "42a8cf93a7471a3331887d155efd4a7413a3576d80fe61ed70c6745738697486"
SUBSET = "28741aa45f77892e9dec33ede97a3a79b7570817a999ae1db51ae3422f0b7e32"
DAY = 86_400_000
MAIN = dict(id="ms_id", ms_time="ms_time", lat="ms_lat", lon="ms_lon",
            depth="ms_depth", mag="ms_mag")
REGION = dict(reg_lat="reg_lat", reg_lon="reg_lon", radius="reg_radius",
              min_depth="min_depth", max_depth="max_depth", min_mag="min_mag")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def issues():
    current = [*MAIN, *REGION, "n3", "n4", "cat_end", "creation_time", "update", "index_time", "t0"]
    prior = [*MAIN.values(), *REGION.values(), "vid", "available", "match", "n3", "n4", "age",
             "cat_end", "creation_time", "update_time"]
    earlier = ["id", "selected_vid", "selected_t0", "selected_cutoff"] + ["prior_" + k for k in prior]
    root = RESULTS / "oaf"
    x = pd.read_csv(root / "issues.csv", usecols=current, float_precision="round_trip")
    old = pd.read_csv(root / "earlier.csv", usecols=earlier, float_precision="round_trip")
    return x.query("n3 >= 1").merge(old, on="id", how="inner", validate="one_to_one", sort=False)


def archive(folder, manifests):
    raw = (folder / "early.json").read_bytes()
    require(sha256(raw).hexdigest() == SUBSET, "Changed first-day manifest")
    entries = json.loads(raw)
    if manifests:
        full = b"".join(path.read_bytes() for path in manifests)
        require(sha256(full).hexdigest() == MANIFEST, "Changed full manifest")
        records = {r["path"]: r for r in map(json.loads, full.splitlines())}
        for item in entries:
            require(all(records[item["path"]][k] == v for k, v in item.items()), item["path"])
    return {Path(item["path"]).name: item for item in entries}


def read(folder, entry):
    raw = (folder / "first" / Path(entry["path"]).name).read_bytes()
    require(len(raw) == entry["bytes"] and sha256(raw).hexdigest() == entry["sha256"],
            f"Invalid archive file {entry['path']}")
    return raw


def product(snapshot, event, update):
    properties = snapshot["properties"]
    aliases = properties["ids"].strip(",").split(",")
    match, = [p for p in properties["products"]["oaf"] if p["updateTime"] == update]
    code = match["code"]
    attrs = match["properties"]
    require(snapshot["id"] == event == attrs["eventsource"] + attrs["eventsourcecode"]
            and event in aliases and code in aliases and match["source"] == "us"
            and match["type"] == "oaf" and match["status"] == "UPDATE"
            and match["id"] == f"urn:usgs-product:us:oaf:{code}:{update}",
            f"{event} product identity mismatch")
    return match


def verify(r, folder, detail, forecast):
    update = int(r.prior_update_time)
    require(forecast["path"] == f"raw/oaf/{r.prior_vid}.json", r.prior_vid)
    snapshot = json.loads(decompress(read(folder, detail)))
    prior = product(snapshot, r.id, update)
    current = product(snapshot, r.id, r.update)
    code = prior["code"]
    require(code == current["code"] and current["indexTime"] == r.index_time,
            f"{r.id} different selected product")

    raw = read(folder, forecast)
    content = prior["contents"]["forecast.json"]
    require(content["url"] == f"https://earthquake.usgs.gov/product/oaf/{code}/us/{update}/forecast.json"
            and content["length"] == len(raw)
            and content["sha256"] == b64encode(sha256(raw).digest()).decode("ascii"),
            f"{r.id} prior content mismatch")
    earlier = json.loads(raw)
    # Prior timeStart is a rounded product clock. Public availability is indexTime.
    start, = {window["timeStart"] for window in earlier["forecast"]}
    index = prior["indexTime"]
    require(earlier["creationTime"] == r.prior_creation_time == r.prior_cat_end
            <= start <= update <= index < r.selected_cutoff,
            f"{r.id} invalid prior chronology")
    obs = earlier["observations"]
    counts = [a["count"] for a in obs]
    require([a["magnitude"] for a in obs] == list(range(3, 8))
            and all(type(n) is int and n >= 0 for n in counts)
            and counts == sorted(counts, reverse=True)
            and counts[:2] == [r.prior_n3, r.prior_n4], f"{r.id} prior count mismatch")
    return dict(prior_time_start=start, prior_index_time=index, prior_source=prior["source"],
                prior_code=code, snapshot_path=detail["path"], snapshot_sha256=detail["sha256"],
                prior_sha256=forecast["sha256"])


def audit(r, folder, entries):
    require(r.prior_available == 1 and r.id == r.prior_ms_id
            and r.prior_vid == f"{r.id}/{int(r.prior_update_time)}"
            and r.selected_vid == f"{r.id}/{r.update}" and r.selected_t0 == r.t0
            and r.ms_time < r.selected_cutoff == r.cat_end == r.creation_time
            <= r.update <= r.index_time < r.t0, f"{r.id} invalid issue")
    main = all(getattr(r, k) == getattr(r, "prior_" + v) for k, v in MAIN.items())
    region = all(getattr(r, k) == getattr(r, "prior_" + v) for k, v in REGION.items())
    require(r.prior_match == int(main and region), f"{r.id} prior_match disagrees with issued fields")
    detail = entries.get(f"{r.id}.geojson.gz")
    forecast = entries.get(f"{int(r.prior_update_time)}.json")
    require((detail is None) == (forecast is None), f"{r.id} incomplete archive pair")
    evidence = verify(r, folder, detail, forecast) if detail else {}
    checks = {
        "no_archive": bool(evidence),
        "mainshock_changed": main,
        "region_changed": region,
        "not_day_one": r.prior_age == 1 and r.prior_cat_end - r.prior_ms_time == DAY,
        "counts_revised": (0 <= r.prior_n4 <= r.n4 and r.prior_n3 <= r.n3
                           and 0 <= r.prior_n3 - r.prior_n4 <= r.n3 - r.n4),
    }
    reasons = [reason for reason, ok in checks.items() if not ok]
    usable = not reasons
    return dict(id=r.id, verified=int(bool(evidence)), has_day1=int(usable),
                d1_3=int(r.prior_n3) if usable else 0, d1_4=int(r.prior_n4) if usable else 0,
                reason="|".join(reasons) or "usable", day1_vid=r.prior_vid,
                day1_cat_end=int(r.prior_cat_end), day1_creation_time=int(r.prior_creation_time),
                day1_update_time=int(r.prior_update_time), issue_cutoff=r.selected_cutoff, **evidence)


def history(folder, manifests=()):
    entries = archive(folder, manifests)
    rows = [audit(r, folder, entries) for r in issues().itertuples(index=False)]
    result = pd.DataFrame(rows).astype({"prior_time_start": "Int64", "prior_index_time": "Int64"})
    require(len(result) == 47 and 2 * result.verified.sum() == len(entries), "Changed archive coverage")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--manifest", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    table = history(args.source, args.manifest)
    path = RESULTS / "crossfield" / "history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(table.reason.value_counts().to_string())
