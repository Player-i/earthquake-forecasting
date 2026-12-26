"""Outcome-blind public OAF discovery and release-clock availability audit.

Read only event IDs, product metadata, and archived cell/geometry/clock
columns (no forecast probabilities, outcome counts, labels or raw catalogs).
Raw discovery and product metadata responses remain outside Git.
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.fetch import API, products
from forecast_v523.labels import checked, angle
from forecast_v551.cohort import META
from forecast_v552.older import request, has_hash

ROOT = Path(__file__).resolve().parents[1]
PRIOR_PINS = {
    'results/v5.23/manifest.csv': '9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60',
    'results/v5.24/manifest.csv': '0f7bebcbf317a5d9cacc12f5b22caa482ce5887e91f7c81aad6df1f87e435269',
    'results/v5.31/manifest.csv': '93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88',
    'results/v5.32/manifest.csv': '9e54919e76de5f92c52364e64d70101680c8aaf8d2e96974c396c32674526813',
    'results/v5.35/manifest.csv': 'f422f693c96b1ae0e55290276881adca8cb28f0b793da45986a2e61cafdb600b',
    'results/v5.36/manifest.csv': '8a70ad3621ab1d99f30c7e971f709b25fb1cfc96d5b262d64af391d6a82e6aa6',
    'results/v5.38/manifest.csv': '8a224c690eca0a4e54d90a12872cedfef0c32461aeeec0d26798b8ff574a003a',
    'results/v5.39/manifest.csv': '622524dbf5e4f7a02705822b2ab0622638d302cdb06b2262df1ce5cdfc383ce5',
    'results/v5.40/manifest.csv': '3a9d9e474e3e88c62bf6eb98b5859c001bc61710de8804fe25485952520a96ac',
    'results/v5.41/manifest.csv': 'd7e83305fe19d754ebb73f0fc4f36ab5791faabb59ebfa4ed97c2bc7738e65dd',
    'results/v5.42/manifest.csv': '1c1c0737ef4a8b9a3c646976ea83bed281a5c13ce64c37260866e84a796468f8',
    'results/v5.43/manifest.csv': '53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327',
    'results/v5.44/manifest.csv': 'e672ea84cb8b09752a9519f98bb00977d60bbff40497b88fe7c08e8a70079e44',
    'results/v5.45/manifest.csv': '0d4bf1ed36f6485808a3930dc39f2a0de4ffbe30baf6ece05e64d406443c3bb2',
    'results/v5.46/manifest.csv': '494bc44737ae8cb3eee77ca813bdd7145ba1ad0721f893f1af7f86ce72c44f4f',
    'results/v5.47/manifest.csv': '4b12de4870e2fd235f71afd2fadc9131c26c9b78abb516a0ff047a30a007e6f9',
    'results/v5.48/manifest.csv': 'e74c84fabed7c821bdb4e3ab3a0cd39e4251c67f5db0793f460a572ba6c99702',
    'results/v5.49/manifest.csv': 'd02423a8af7ee9f0c37281dff2bbe4cdf583ee6561df045d6d194c481ee5e0a8',
    'results/v5.50/screen.csv': '8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a',
    'results/v5.51/manifest.csv': '386d923a01c3027c23f4989aa358ad84910f1097a1a2853f17cb9126929d7a1d',
    'results/v5.51/screen.csv': '3c5928001b94f30662db59ff6d20509aba6ef7746f609637c738c1f9c8967664',
    'results/v5.53/manifest.csv': '9d2d407cb63d06da841edac935dfd8c82cd8014370e0f67dc9c1009fb361a5f2',
    'results/v5.53/screen.csv': 'd3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15',
    'results/v5.54/manifest.csv': 'efe74665db209c53f3698e7a216f6b3ea9e14945cda630565ca405f347d45a12',
    'results/v5.54/screen.csv': '9419440623e2918728eace9b179a74b621414e08381a3beb04100de78b5c48f5',
    'results/v5.55/manifest.csv': 'd6ca6ca2aa40a05c8810e980972d4e510c81f37634234bf9c278f76b25eb2054',
    'results/v5.56/manifest.csv': '1e56397c04d287456779b201b13b9a9f7cd020ca9efd435eee9168ad4abbcdd4',
    'results/v5.56/screen.csv': 'b47a4f972ade9f6b17d69b635a7c11c8064fca9a925f7000793453a64141b707',
    'results/v5.57/manifest.csv': '93303ef427d3e3c161560a1ae4b84706e0d548e9fcf21bcb76c1251b42dd4891',
    'results/v5.57/screen.csv': '48078f9a45c0b354a516d7b58532ca758b0a194e7baa070878a45192de7c378c',
    'results/v5.58/manifest.csv': '3c7e0c834f1159b5888313cba270e603c863ceea7285bf057005fc4b6a918397',
    'results/v5.58/screen.csv': '0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f',
    'results/v5.59/screen.csv': '1930fb733fca9ca6daec0d6eb0716eb2c268ab9f9054240bdca1806438ad0504',
}
DISCOVERY = (
    ("2024.json", "2024-01-01", "2024-12-01"),
    ("2024-12-01.json", "2024-12-01", "2025-12-01"),
    ("2026-01-01.json", "2026-01-01", "2026-08-23"),
)
ANCHORAGE = ("us1000hyfh", "ak018fcnsk91")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ms(date):
    return pd.Timestamp(date, tz="UTC").value // 10**6


def reserved_events():
    ids = set()
    for path, pin in PRIOR_PINS.items():
        p = ROOT / path
        if digest(p) != pin:
            raise ValueError(f"Changed prior metadata: {path}")
        with p.open() as stream:
            ids.update(row.get("event") for row in csv.DictReader(stream) if row.get("event"))
    return ids


def discover(work, retrieve):
    surveys, ledger = [], []
    for name, start, end in DISCOVERY:
        url = (f"{API}?format=geojson&producttype=oaf"
               f"&starttime={start}&endtime={end}")
        p = work / name
        obj = request(url, p) if retrieve else json.loads(p.read_bytes())
        ids = [f["id"] for f in obj["features"]]
        if obj["metadata"]["count"] != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Incomplete or duplicate discovery")
        ledger.append(dict(query=url, count=len(ids), event_ids=sorted(ids), sha256=digest(p)))
        surveys.append(obj["features"])
    return surveys, ledger


def cached_products(event, cache, retrieve):
    p = cache / (event + ".json")
    if retrieve:
        ps = products(event, cache)
    else:
        ps = json.loads(p.read_bytes())["properties"].get("products", {}).get("oaf", [])
    return ps, json.loads(p.read_bytes()), digest(p)


def aliases(feature):
    return set(feature["properties"].get("ids", "").strip(",").split(",")) | {feature["id"]}


def metadata_pairs(products_, origin):
    """A necessary but not sufficient 30-day eligibility condition.

    Restrict to source us, published paired hashes, 60-day age, index not
    before version update and possible mature target start after index+5m.
    Deliberately don't infer the actual forecast start from issue time.
    """
    rows = []
    for p in products_:
        u, i = p.get("updateTime"), p.get("indexTime")
        if not (p.get("source") == "us" and p.get("type") == "oaf"
                and p.get("status") == "UPDATE" and type(u) == type(i) == int
                and u <= i and u >= origin + 60 * DAY):
            continue
        if not ((u >= ms("2024-12-01") and i+30*DAY+300000 <= ms("2025-12-01"))
                or (u >= ms("2026-01-01") and i+30*DAY+300000 <= ms("2026-11-20"))):
            continue
        if has_hash(p, "forecast.json") and has_hash(p, "forecast_data.json"):
            rows.append((p["source"], p["code"], u, i))
    return sorted(rows)


def candidate(feature, known, cache, retrieve):
    event = feature["id"]
    if aliases(feature) & known:
        return dict(event=event, status="prior_alias"), []
    lon, lat, _ = feature["geometry"]["coordinates"]
    # Conservative preliminary screen: don't even request the OAF detail of
    # mainshocks within the protected cap, in either period.
    if 111.12*angle(34.5, -118., lat, lon) <= 600.:
        return dict(event=event, status="sealed_cap_mainshock"), []
    ps, obj, pin = cached_products(event, cache, retrieve)
    if aliases(obj) & known:
        return dict(event=event, status="prior_alias", sha256=pin), []
    pairs = metadata_pairs(ps, feature["properties"]["time"])
    row = dict(event=event, status="potential" if pairs else "no_eligible_metadata_pair",
               n_potential=len(pairs), n_oaf=len(ps), sha256=pin)
    return row, [(event, source, code, update, index) for source, code, update, index in pairs]


def archive_screen(data, pot, pairs):
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), usecols=META,
                    low_memory=False, float_precision="round_trip")
    v = v[v.event.isin(pot)]
    known = set(zip(v.event, v.source, v.code, v.update_time))
    unmatched = [list(r[:4]) for r in pairs if r[:4] not in known]
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=["vid", "kind", "label", "mag", "above_main", "t0", "t1"])
    w = w[(w.kind == "issued") & (w.label == "1 Month") & ~w.above_main & w.mag.isin([3,4])]
    keys = ["vid", "t0", "t1"]
    m = w[w.mag == 3][keys].merge(w[w.mag == 4][keys], on=keys, validate="one_to_one")
    q = v.merge(m, on="vid", validate="one_to_one")
    structural = (
        q.source.eq("us") & q.has_fd & ~q.region_filled
        & q.model_name.str.startswith("Reasenberg-Jones", na=False)
        & q.region_class.eq("['SphRegionCircle']")
        & (q.cat_end-q.ms_time >= 60*DAY)
        & (q.cat_end <= q.creation_time) & (q.creation_time <= q.update_time)
        & (q.t1-q.t0 == 30*DAY) & ((q.creation_time-q.ms_time)%DAY==0)
    )
    q = q[structural].copy()
    q["lead_ms"] = q.t0-q.update_time
    calendar = (((q.t0 >= ms("2024-12-01")) & (q.t1 <= ms("2025-12-01")))
                | ((q.t0 >= ms("2026-01-01")) & (q.t1 <= ms("2026-11-20"))))
    def lead_summary(rows):
        return dict(rows=len(rows), events=rows.event.nunique(),
                    positive_update_lead=int((rows.lead_ms > 0).sum()),
                    five_minute_update_lead=int((rows.lead_ms >= 300000).sum()),
                    min_update_lead_ms=int(rows.lead_ms.min()) if len(rows) else None,
                    max_update_lead_ms=int(rows.lead_ms.max()) if len(rows) else None)
    return dict(metadata_pair_count=len(pairs), unmatched_metadata_pairs=len(unmatched),
                unmatched_pair_keys=unmatched, structural=lead_summary(q),
                permitted_calendar=lead_summary(q[calendar]),
                by_event={event: lead_summary(part) for event, part in q.groupby("event",sort=True)})


def run(data, work, retrieve=False):
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "meta"
    cache.mkdir(exist_ok=True)
    known = reserved_events()
    surveys, discovery = discover(work, retrieve)
    new = [f for survey in surveys[1:] for f in survey if f["id"] not in known]
    if len({f["id"] for f in new}) != len(new):
        raise ValueError("Overlapping discovery periods")
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda f: candidate(f, known, cache, retrieve), new))
    audit_rows = [row for row, _ in rows]
    pairs = [pair for _, ps in rows for pair in ps]
    pot = {row["event"] for row in audit_rows if row["status"] == "potential"}
    historical = []
    for event in ANCHORAGE:
        ps, _, pin = cached_products(event, cache, retrieve)
        historical.append(dict(event=event, oaf=len(ps),
                               update=sum(p.get("status")=="UPDATE" for p in ps),
                               hashed_pairs=sum(has_hash(p,"forecast.json") and has_hash(p,"forecast_data.json") for p in ps),
                               sha256=pin))
    return dict(discovery=discovery, previously_unlisted_event_ids=len(new),
                candidate_statuses=dict(sorted(Counter(row["status"] for row in audit_rows).items())),
                candidate_metadata=audit_rows, anchorage=historical,
                pinned_archive=archive_screen(data, pot, pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--retrieve", action="store_true", help="Fetch missing public metadata only")
    a = p.parse_args()
    print(json.dumps(run(a.data, a.work, a.retrieve), indent=2, sort_keys=True))
