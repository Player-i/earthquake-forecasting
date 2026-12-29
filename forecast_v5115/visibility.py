"""Offline reference-relative visibility calibration. No real source acquisition.

The supplied data are aggregate reference-event/snapshot decisions, not unique
earthquakes or physical detection probabilities. The independent steward must
authenticate receipts, source identities, scope and matching outside this code.
Hash checks bind those attestations but do not establish authenticity.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

AGE = (0, .5, 2, 7, 30)
LAG = (0, 1, 2, 7, 28)
MAGNITUDE = (2, 2.95, 3.95, "inf")
KEYS = frozenset(itertools.product(range(4), range(4), range(3)))
MAX_COUNT = (1 << 52) - 1
BOOTSTRAP_DRAWS = 2000
SEED = 5115
MIN_GROUPS = 20
# Frozen V5.115 origin-day *slots* are indexed by their UTC-noon issue
# cutoff. Intervals are [noon, next noon); full 28-slot block ends at noon
# following origin-day slot 28. A fixed maturity cutoff at group end+28d
# may therefore exceed the initial metadata-only 56-slot clock audit by one.
CALENDAR = {
    "train_start": "2024-07-01T12:00:00Z",
    "train_end": "2024-07-29T12:00:00Z",
    "validation_start": "2025-01-01T12:00:00Z",
    "validation_end": "2025-01-29T12:00:00Z",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    need(isinstance(data, bytes), "expected immutable bytes")
    return hashlib.sha256(data).hexdigest()


def digest(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def canonical_sha(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def parse(data, expected, label):
    need(digest(expected) and sha(data) == expected, label + " hash lock mismatch")
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            need(key not in obj, label + " duplicate JSON key")
            obj[key] = value
        return obj
    def reject(value):
        raise ValueError(label + " nonfinite JSON")
    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def schema(obj, names, label):
    need(type(obj) is dict and set(obj) == set(names.split()), label + " schema mismatch")


def utc(s, *, daily=False):
    # Exact UTC second resolution prevents inconsistent clock interpretation.
    need(isinstance(s, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", s),
         "noncanonical UTC clock")
    t = datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    need(not daily or (t.hour, t.minute, t.second) == (12, 0, 0),
         "daily cutoffs must be UTC noon")
    return t


def count(value):
    need(type(value) is int and 0 <= value <= MAX_COUNT, "invalid aggregate count")
    return value


def total(values):
    value = sum(values)
    return count(value)


def validate_scope(scope, expected_scope_sha256):
    schema(scope, "source regime native_cells_sha256 eligibility_sha256 alias_map_sha256 "
           "cohort_construction_sha256 age_edges_days lag_edges_days magnitude_edges "
           "snapshot_clock reference_days reference_rule availability_kind disjoint_groups_attestation_sha256",
           "scope")
    need(digest(expected_scope_sha256) and canonical_sha(scope) == expected_scope_sha256,
         "scope differs from independently frozen scope")
    need(all(isinstance(scope[k], str) and scope[k].strip() for k in ("source", "regime")),
         "missing source regime")
    need(all(digest(scope[k]) for k in ("native_cells_sha256", "eligibility_sha256", "alias_map_sha256",
                                       "cohort_construction_sha256", "disjoint_groups_attestation_sha256")),
         "missing independently attested native geometry or cohort construction")
    need(tuple(scope["age_edges_days"]) == AGE and tuple(scope["lag_edges_days"]) == LAG
         and tuple(scope["magnitude_edges"]) == MAGNITUDE, "age/lag/magnitude stratum mismatch")
    need(scope["snapshot_clock"] == "UTC-noon-daily" and type(scope["reference_days"]) is int
         and scope["reference_days"] == 28
         and scope["reference_rule"] == "origin-noon-slot-start-plus-28d",
         "invalid snapshot/reference deadline law")
    # The steward attests each event in [day-noon,next-day-noon) uses
    # exactly its own origin-slot start noon +28d reference snapshot.
    # This fixes the calendar-relative reference; it is not 28 exact elapsed
    # days per event. Group end+28d is a conservative maturity upper bound,
    # NEVER a common reference snapshot for multiple origin-day slots.
    # Git timestamps alone do not authenticate publication; keep the proxy out
    # of this promotion-oriented gate rather than mislabel it as a receipt.
    need(scope["availability_kind"] == "independently-authenticated-public-receipt",
         "not authenticated original daily availability")


def validate_manifest(manifest, expected_scope_sha256):
    schema(manifest, "schema scope source_receipt_sha256 aggregate_sha256 assessment_issue "
           "train_start train_end validation_start validation_end groups", "lock")
    need(manifest["schema"] == "v5.115-visibility-lock-v1", "unknown lock version")
    validate_scope(manifest["scope"], expected_scope_sha256)
    need(digest(manifest["source_receipt_sha256"]) and digest(manifest["aggregate_sha256"]),
         "missing source/aggregate locks")
    need(all(manifest[key] == value for key,value in CALENDAR.items()),
         "calendar differs from frozen V5.115 origin-day slots")
    assessment = utc(manifest["assessment_issue"])
    start, end, val_start, val_end = (utc(manifest[k], daily=True) for k in
                                      ("train_start", "train_end", "validation_start", "validation_end"))
    delay = timedelta(days=28)
    need(start < end and end + delay < val_start < val_end and val_end + delay < assessment,
         "chronology, independent maturity, or assessment cutoff violated")
    need(type(manifest["groups"]) is list and manifest["groups"], "missing group inventory")
    groups = {}
    for g in manifest["groups"]:
        schema(g, "group_sha256 split start end width_days maturity_upper_bound", "group")
        key = g["group_sha256"]
        need(digest(key) and key not in groups, "duplicate/missing group identity")
        a, b, ref = (utc(g[k], daily=True) for k in ("start", "end", "maturity_upper_bound"))
        need(type(g["width_days"]) is int and 1 <= g["width_days"] <= 28
             and b-a == timedelta(days=g["width_days"])
             and ref == b + delay, "invalid group width, maturity or calendar")
        split = g["split"]
        if split == "train":
            need(start <= a < b <= end and ref < val_start, "training group outside frozen mature block")
        elif split == "validation":
            need(val_start <= a < b <= val_end and ref < assessment,
                 "validation group outside mature preassessment block")
        else:
            raise ValueError("unknown split")
        groups[key] = (split, a, b, ref)
    need({g[0] for g in groups.values()} == {"train", "validation"}, "both blocks required")
    # Every UTC-noon slot of both *full* frozen blocks through end+28d
    # must be attested, even if there were no sequences on a block day.
    # This includes the terminal mature-reference date and is deliberately
    # one day stricter than the initial metadata-only clock audit.
    expected_cuts = set()
    for a,b in ((start,end),(val_start,val_end)):
        day = a
        while day <= b+delay:
            expected_cuts.add(day)
            day += timedelta(days=1)
    return assessment, groups, expected_cuts


def validate_receipts(receipt, scope_sha256, expected_cuts):
    schema(receipt, "schema scope_sha256 cutoff_inventory", "receipt")
    need(receipt["schema"] == "v5.115-visibility-receipts-v1"
         and receipt["scope_sha256"] == scope_sha256, "receipt scope mismatch")
    need(type(receipt["cutoff_inventory"]) is list, "invalid receipt inventory")
    seen = set()
    for rec in receipt["cutoff_inventory"]:
        schema(rec, "cutoff receipt_time content_sha256 receipt_evidence_sha256 complete",
               "receipt row")
        cutoff, available = utc(rec["cutoff"], daily=True), utc(rec["receipt_time"])
        need(cutoff not in seen and cutoff in expected_cuts and available.date() == cutoff.date() and available < cutoff,
             "duplicate, extra, wrong-day or noncausal receipt")
        need(rec["complete"] is True and digest(rec["content_sha256"])
             and digest(rec["receipt_evidence_sha256"]), "missing complete snapshot evidence")
        seen.add(cutoff)
    need(seen == expected_cuts, "missing daily vintages; never zero-fill absent source")


def validate_rows(payload, scope_sha256, groups):
    schema(payload, "schema scope_sha256 rows", "aggregate")
    need(payload["schema"] == "v5.115-visibility-aggregate-v1"
         and payload["scope_sha256"] == scope_sha256, "aggregate scope mismatch")
    need(type(payload["rows"]) is list, "missing aggregate rows")
    seen = {}
    for row in payload["rows"]:
        schema(row, "group_sha256 age lag magnitude n y issue_only migrated reentered", "row")
        group = row["group_sha256"]
        need(digest(group) and group in groups, "unknown group")
        key = tuple(row[k] for k in ("age", "lag", "magnitude"))
        need(all(type(k) is int for k in key) and key in KEYS, "invalid stratum")
        index = (group, key)
        need(index not in seen, "duplicate group/stratum")
        n,y,issue_only,migrated,reentered = (count(row[k]) for k in
                                           ("n","y","issue_only","migrated","reentered"))
        # migrated = reference member present under canonical ID but in wrong
        # native eligibility/cell/bin now, hence excluded from y. Reentered may
        # be currently matched; it still falsifies monotone first appearance.
        need(y <= n and migrated <= n-y and reentered <= n, "inconsistent match counts")
        seen[index] = (n,y,issue_only,migrated,reentered)
    need(set(seen) == {(g,k) for g in groups for k in KEYS},
         "missing group/stratum: unknown is not zero")
    return seen


def fit(rows, groups):
    pooled = defaultdict(lambda: [0,0])
    cells = defaultdict(lambda: [0,0])
    for (g,k),(n,y,_,_,_) in rows.items():
        if groups[g][0] != "train":
            continue
        for d,key in ((pooled,k[1:]), (cells,k)):
            d[key] = [total((d[key][0],n)), total((d[key][1],y))]
    def rates(table):
        return {k: (y+.5)/(n+1) for k,(n,y) in table.items() if n}
    return rates(pooled),rates(cells),cells


def score(n,y,p):
    need(type(n) is int and type(y) is int and 0 <= y <= n and 0 < p < 1,
         "invalid Bernoulli score")
    return (math.fsum((y*math.log(p), (n-y)*math.log1p(-p))),
            math.fsum((y*(1-p)**2, (n-y)*p*p)))


def quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    i = (len(ordered)-1)*p
    lo,hi = math.floor(i),math.ceil(i)
    return ordered[lo] + (i-lo)*(ordered[hi]-ordered[lo])


def bootstrap(group_summaries):
    # Repeated report/snapshot decisions stay together inside a sequence.
    rng = random.Random(SEED)
    values = []
    empty = 0
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = [rng.choice(group_summaries) for _ in group_summaries]
        n = sum(row[0] for row in sampled)
        if not n:
            empty += 1
            continue
        values.append(math.fsum(row[1] for row in sampled)/n)
    return [quantile(values,.025),quantile(values,.975)],empty


def evaluate(lock_bytes, expected_lock_sha256, expected_scope_sha256, receipt_bytes, aggregate_bytes):
    """Verify offline provenance declarations then score *calibration* only.

    expected_* SHA values must be obtained from separately committed,
    independently reviewed protocol/lock; they are never inferred from input.
    """
    m = parse(lock_bytes, expected_lock_sha256, "lock")
    assessment,groups,expected_cuts = validate_manifest(m, expected_scope_sha256)
    receipt = parse(receipt_bytes,m["source_receipt_sha256"],"receipt")
    validate_receipts(receipt,expected_scope_sha256,expected_cuts)
    payload = parse(aggregate_bytes,m["aggregate_sha256"],"aggregate")
    rows = validate_rows(payload,expected_scope_sha256,groups)
    p0,p1,_ = fit(rows,groups)
    positive_validation = set()
    nonempty_groups = {"train":set(), "validation":set()}
    summary = defaultdict(lambda:[0,[],[],[],[]])
    totals_by_split = {"train":[0,0,0,0,0],"validation":[0,0,0,0,0]}
    for (g,k),vals in rows.items():
        split=groups[g][0]
        if vals[0]:
            nonempty_groups[split].add(g)
        totals_by_split[split] = [total((a,b)) for a,b in zip(totals_by_split[split],vals)]
        if split!="validation":
            continue
        n,y,*_ = vals
        s=summary[g]  # explicit zero-report validation groups retained
        if not n:
            continue
        positive_validation.add(k)
        need(k in p1 and k[1:] in p0,"positive validation stratum lacks training support")
        l0,b0=score(n,y,p0[k[1:]])
        l1,b1=score(n,y,p1[k])
        s[0]=total((s[0],n))
        for dst,v in zip(s[1:],(l0,l1,b0,b1)):
            dst.append(v)
    group_summaries=[]
    for g,s in sorted(summary.items()):
        base,candidate,brier0,brier1=(math.fsum(x) for x in s[1:])
        group_summaries.append((s[0],candidate-base,base,candidate,brier0,brier1))
    n=total(x[0] for x in group_summaries)
    ng_train=sum(g[0]=="train" for g in groups.values())
    ng_val=sum(g[0]=="validation" for g in groups.values())
    b0,b1=(math.fsum(x[i] for x in group_summaries) for i in (4,5))
    l0,l1=(math.fsum(x[i] for x in group_summaries) for i in (2,3))
    delta=math.fsum(x[1] for x in group_summaries)
    interval,empty=bootstrap(group_summaries)
    all_supported=set(p1)==KEYS and positive_validation==KEYS
    no_contamination=all(sum(vals[2:])==0 for vals in totals_by_split.values())
    screen=bool(n and all_supported and no_contamination
                and len(nonempty_groups["train"])>=MIN_GROUPS
                and len(nonempty_groups["validation"])>=MIN_GROUPS and interval[0] is not None and interval[0]>0 and b1<=b0)
    return {
        "status":"calibration_validation_only",
        "scope_sha256":expected_scope_sha256,
        "reference_population":"reference catalog at each origin-noon-slot start plus 28d; not physical detection",
        "unit":"reference-event x daily-snapshot Bernoulli decision; repeated lags not unique events",
        "n_groups":{"train":ng_train,"validation":ng_val},
        "n_nonempty_groups":{k:len(v) for k,v in nonempty_groups.items()},
        "counts_by_split":{k:dict(zip(("n","y","issue_only","migrated","reentered"),v))
                           for k,v in totals_by_split.items()},
        "positive_train_strata":len(p1),
        "positive_validation_strata":len(positive_validation),
        "all_strata_supported":all_supported,
        "zero_contamination":no_contamination,
        "validation_n":n,
        "validation_baseline_total_log_score":l0 if n else None,
        "validation_candidate_total_log_score":l1 if n else None,
        "validation_delta_log_score_per_decision":delta/n if n else None,
        "validation_delta_log_score_per_decision_95":interval,
        "validation_brier_baseline":b0/n if n else None,
        "validation_brier_candidate":b1/n if n else None,
        "bootstrap_empty_draws":empty,
        "pure_thinning_calibration_screen_passed":screen,
        "physical_detection_identified":False,
        "operational_forecast_promotion":False,
        "actual_assessment_score":None,
    }
