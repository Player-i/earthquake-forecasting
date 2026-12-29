"""Tiny fabricated aggregate fixtures only; no real source or assessment."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import math
import unittest

from forecast_v5115 import visibility as v


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def utc(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def fixture():
    ts = {k:v.utc(date,daily=True) for k,date in v.CALENDAR.items()}
    scope={
        "source":"invented", "regime":"invented",
        "native_cells_sha256":"a"*64, "eligibility_sha256":"b"*64,
        "alias_map_sha256":"c"*64, "cohort_construction_sha256":"d"*64,
        "disjoint_groups_attestation_sha256":"e"*64,
        "age_edges_days":list(v.AGE), "lag_edges_days":list(v.LAG),
        "magnitude_edges":list(v.MAGNITUDE), "snapshot_clock":"UTC-noon-daily",
        "reference_days":28, "reference_rule":"origin-noon-slot-start-plus-28d", "availability_kind":"independently-authenticated-public-receipt",
    }
    scope_sha=v.canonical_sha(scope)
    groups=[]
    cuts=set()
    rows=[]
    for split,name in (("train","1"),("validation","2")):
        start=ts[split+"_start"]
        full_end=ts[split+"_end"]
        end=start+timedelta(days=1)
        ref=end+timedelta(days=28)
        groups.append(dict(group_sha256=name*64,split=split,
                           start=utc(start),end=utc(end),width_days=1,maturity_upper_bound=utc(ref)))
        day=start
        while day<=full_end+timedelta(days=28):
            cuts.add(day)
            day+=timedelta(days=1)
        for age,lag,mag in sorted(v.KEYS):
            rows.append(dict(group_sha256=name*64,age=age,lag=lag,magnitude=mag,
                             n=2,y=0 if age<2 else 2,issue_only=0,migrated=0,reentered=0))
    receipt={"schema":"v5.115-visibility-receipts-v1","scope_sha256":scope_sha,
             "cutoff_inventory":[dict(cutoff=utc(t),receipt_time=utc(t-timedelta(seconds=1)),
                                      content_sha256="f"*64,receipt_evidence_sha256="0"*64,
                                      complete=True) for t in sorted(cuts)]}
    aggregate={"schema":"v5.115-visibility-aggregate-v1","scope_sha256":scope_sha,"rows":rows}
    lock={"schema":"v5.115-visibility-lock-v1","scope":scope,
          **v.CALENDAR,
          "assessment_issue":"2025-03-01T12:00:00Z","groups":groups}
    return lock,receipt,aggregate,scope_sha


def run(lock,receipt,aggregate,scope_sha):
    lock=deepcopy(lock)
    rb,ab=encode(receipt),encode(aggregate)
    lock.update(source_receipt_sha256=v.sha(rb),aggregate_sha256=v.sha(ab))
    lb=encode(lock)
    return v.evaluate(lb,v.sha(lb),scope_sha,rb,ab)


class VisibilityTest(unittest.TestCase):
    def test_tiny_fixture_matches_bernoulli_formula(self):
        x=run(*fixture())
        # Training p0=.5, p1=.5/3 or 2.5/3; validation exactly repeats
        # fabricated pattern. No suggestion of real model skill.
        self.assertEqual(x["validation_n"],96)
        self.assertAlmostEqual(x["validation_baseline_total_log_score"],96*math.log(.5),places=11)
        self.assertAlmostEqual(x["validation_candidate_total_log_score"],96*math.log(2.5/3),places=11)
        self.assertAlmostEqual(x["validation_delta_log_score_per_decision"],math.log(5/3),places=12)
        self.assertAlmostEqual(x["validation_brier_candidate"],(1/6)**2,places=12)
        self.assertTrue(x["all_strata_supported"])
        self.assertFalse(x["pure_thinning_calibration_screen_passed"])
        self.assertFalse(x["physical_detection_identified"])
        self.assertIsNone(x["actual_assessment_score"])

    def test_missing_rows_and_receipts_fail(self):
        l,r,a,s=fixture()
        r["cutoff_inventory"].pop()
        with self.assertRaisesRegex(ValueError,"missing daily vintages"):
            run(l,r,a,s)
        l,r,a,s=fixture()
        a["rows"].pop()
        with self.assertRaisesRegex(ValueError,"missing group/stratum"):
            run(l,r,a,s)

    def test_duplicate_rows_fail(self):
        l,r,a,s=fixture()
        a["rows"].append(deepcopy(a["rows"][0]))
        with self.assertRaisesRegex(ValueError,"duplicate group/stratum"):
            run(l,r,a,s)

    def test_timestamp_and_wrong_day_receipt_fail(self):
        for mode in ("tie","wrong_day"):
            l,r,a,s=fixture()
            row=r["cutoff_inventory"][0]
            row["receipt_time"]=row["cutoff"] if mode=="tie" else utc(v.utc(row["cutoff"])-timedelta(hours=13))
            with self.assertRaisesRegex(ValueError,"noncausal receipt"):
                run(l,r,a,s)
        l,r,a,s=fixture()
        l["assessment_issue"]=l["validation_end"]
        with self.assertRaisesRegex(ValueError,"chronology"):
            run(l,r,a,s)


    def test_noon_cutoff_and_frozen_calendar_enforced(self):
        l,r,a,s=fixture()
        r["cutoff_inventory"][0]["cutoff"]="2024-07-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError,"UTC noon"):
            run(l,r,a,s)
        l,r,a,s=fixture()
        l["train_start"]="2024-07-02T12:00:00Z"
        with self.assertRaisesRegex(ValueError,"calendar differs"):
            run(l,r,a,s)

    def test_full_group_end_maturity_and_inventory(self):
        l,r,a,s=fixture()
        self.assertEqual(len(r["cutoff_inventory"]),114)
        # Metadata audit covers 56 nominal slots/block; the terminal
        # full-block end+28d noon is additionally required for admission.
        r["cutoff_inventory"]=[row for row in r["cutoff_inventory"]
                               if row["cutoff"]!="2024-08-26T12:00:00Z"]
        with self.assertRaisesRegex(ValueError,"missing daily vintages"):
            run(l,r,a,s)
        l,r,a,s=fixture()
        l["groups"][0]["width_days"]=2
        with self.assertRaisesRegex(ValueError,"invalid group width"):
            run(l,r,a,s)
        l,r,a,s=fixture()
        l["groups"][0]["maturity_upper_bound"]="2024-07-29T12:00:00Z"
        with self.assertRaisesRegex(ValueError,"invalid group width"):
            run(l,r,a,s)


    def test_group_endpoint_cannot_be_reference_rule(self):
        l,r,a,s=fixture()
        l["scope"]["reference_rule"]="group-end-plus-28d"
        with self.assertRaisesRegex(ValueError,"reference deadline law"):
            run(l,r,a,v.canonical_sha(l["scope"]))

    def test_proxy_and_scope_fail(self):
        l,r,a,s=fixture()
        l["scope"]["availability_kind"]="git-time-proxy"
        with self.assertRaisesRegex(ValueError,"scope differs"):
            run(l,r,a,s)
        with self.assertRaisesRegex(ValueError,"not authenticated"):
            run(l,r,a,v.canonical_sha(l["scope"]))

    def test_hash_checks_fail(self):
        l,r,a,s=fixture()
        rb,ab=encode(r),encode(a)
        l.update(source_receipt_sha256=v.sha(rb),aggregate_sha256=v.sha(ab))
        lb=encode(l)
        for args in ((lb,"1"*64,s,rb,ab),(lb,v.sha(lb),s,rb+b" ",ab),
                     (lb,v.sha(lb),s,rb,ab+b" ")):
            with self.subTest(args=args[:2]):
                with self.assertRaisesRegex(ValueError,"hash lock mismatch"):
                    v.evaluate(*args)

    def test_unsupported_stratum_fails_no_extrapolation(self):
        l,r,a,s=fixture()
        a["rows"][0].update(n=0,y=0)
        with self.assertRaisesRegex(ValueError,"lacks training support"):
            run(l,r,a,s)

    def test_empty_rows_are_not_estimated_or_dropped(self):
        l,r,a,s=fixture()
        for row in a["rows"]:
            row.update(n=0,y=0)
        out=run(l,r,a,s)
        self.assertEqual(out["validation_n"],0)
        self.assertEqual(out["n_groups"],{"train":1,"validation":1})
        self.assertEqual(out["bootstrap_empty_draws"],v.BOOTSTRAP_DRAWS)
        self.assertIsNone(out["validation_delta_log_score_per_decision"])
        self.assertFalse(out["all_strata_supported"])


    def test_zero_groups_cannot_fake_independent_support(self):
        l,r,a,s=fixture()
        for g in tuple(l["groups"]):
            originals=[row for row in a["rows"] if row["group_sha256"]==g["group_sha256"]]
            for j in range(19):
                key=v.sha(f"invented_empty_{g['split']}_{j}".encode())
                l["groups"].append(dict(g,group_sha256=key))
                for row in originals:
                    a["rows"].append(dict(row,group_sha256=key,n=0,y=0))
        out=run(l,r,a,s)
        self.assertEqual(out["n_groups"],{"train":20,"validation":20})
        self.assertEqual(out["n_nonempty_groups"],{"train":1,"validation":1})
        self.assertGreater(out["bootstrap_empty_draws"],0)
        self.assertGreater(out["validation_delta_log_score_per_decision_95"][0],0)
        self.assertTrue(out["all_strata_supported"])
        self.assertTrue(out["zero_contamination"])
        self.assertFalse(out["pure_thinning_calibration_screen_passed"])

    def test_contamination_is_detected_not_silently_excluded(self):
        l,r,a,s=fixture()
        a["rows"][0].update(issue_only=1,migrated=1,reentered=1)
        out=run(l,r,a,s)
        self.assertFalse(out["zero_contamination"])
        self.assertEqual(out["counts_by_split"]["train"]["issue_only"],1)
        self.assertEqual(out["counts_by_split"]["train"]["migrated"],1)
        self.assertEqual(out["counts_by_split"]["train"]["reentered"],1)

    def test_invalid_counts_and_strata_reject(self):
        for change in ({"y":3},{"migrated":3},{"reentered":3},{"y":True},{"n":-1},
                       {"age":False},{"lag":5},{"n":2**52}):
            l,r,a,s=fixture()
            a["rows"][0].update(change)
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    run(l,r,a,s)


if __name__=="__main__":
    unittest.main()
