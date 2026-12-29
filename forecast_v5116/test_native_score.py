"""Tiny invented native endpoint and nonidentifiability checks, no real data."""
import math
import unittest
from dataclasses import replace
import numpy as np
from forecast_v5116 import native_score as s


def target(thresholds=(3.,)):
    return s.NativeTarget(2_000_000, 3_000_000, 4_000_000, 'a'*64,
                          ('whole_circle',), -10., 50., thresholds,
                          'preferred_mag', .05, 'frozen_reported_v1', 'b'*64)


def issue(t, binding='c'):
    return s.Issue(t, 1_000_000, 999_998, 1_000_000, 999_999, '7'*64, binding*64, True)


def labels(t, counts=(0,)):
    return s.Outcome(t, counts, t.verify_by_ms, 'e'*64, True)


def exact(i, probs):
    return s.ExactCountMass(i, len(probs)-1, probs, s.EXACT_MASS_KIND, True)


class NativeScoreTests(unittest.TestCase):
    def pair(self, counts=(0,), thresholds=(3.,)):
        t = target(thresholds)
        return issue(t), issue(t, 'd'), labels(t, counts)

    def test_clock_unsigned_underflow_rejected(self):
        with self.assertRaises(ValueError):
            replace(target(), start_ms=np.uint64(1))
        t = replace(target(), start_ms=1)
        with self.assertRaises(ValueError):
            s.Issue(t,1,0,1,0,'7'*64,'c'*64,True)

    def test_binary_exact_and_zeros(self):
        r, c, y = self.pair((1,))
        z = s.binary_pair(r,c,y,.25,.5)
        self.assertAlmostEqual(z['delta_log_nats'], math.log(2))
        self.assertAlmostEqual(z['reference_brier'], .75**2)
        self.assertAlmostEqual(z['candidate_brier'], .5**2)
        z = s.binary_pair(r,c,y,0.,1.)
        self.assertTrue(z['reference_clipped'] and z['candidate_clipped'])
        self.assertAlmostEqual(z['reference_log'], math.log(s.CLIP))
        self.assertAlmostEqual(z['candidate_log'], math.log1p(-s.CLIP))
        quiet = replace(y, counts=(0,))
        z = s.binary_pair(r,c,quiet,0.,1.)
        self.assertLess(z['delta_log_nats'],0.)
        self.assertEqual(s.binary_pair(r,c,quiet,.4,.4)['delta_log_nats'], 0.)

    def test_nested_disjoint_not_sum_marginal_log(self):
        r,c,y = self.pair((5,0), (3.,4.))
        z = s.nested_pair(r,c,y,(.7,.2),(.9,.2))
        self.assertEqual(z['reference_classes'],(1.-.7,.7-.2,.2))
        self.assertAlmostEqual(z['reference_log'],math.log(.5))
        self.assertAlmostEqual(z['candidate_log'],math.log(.7))
        self.assertAlmostEqual(z['delta_log_nats'],math.log(1.4))
        # Quiet, M4+ both use exact disjoint category, not a second log term.
        for counts,p in [((0,0),.3),((2,1),.2)]:
            z=s.nested_pair(r,c,replace(y,counts=counts),(.7,.2),(.9,.2))
            self.assertAlmostEqual(z['reference_log'],math.log(p))
        z=s.nested_pair(r,c,y,(0.,0.),(1.,1.))
        self.assertTrue(z['reference_clipped'] and z['candidate_clipped'])
        self.assertAlmostEqual(math.fsum(z['reference_classes']),1.)
        self.assertAlmostEqual(math.fsum(z['candidate_classes']),1.)
        self.assertTrue(all(x>0 for x in z['reference_classes']))
        self.assertAlmostEqual(z['candidate_classes'][2],1./(1.+2*s.CLIP),places=15)
        self.assertAlmostEqual(z['reference_classes'][0],1./(1.+2*s.CLIP),places=15)

    def test_invalid_rounded_probabilities_and_nesting(self):
        r,c,y=self.pair()
        for p in (-1.,1.1,math.nan,math.inf,True,10**999):
            with self.subTest(p=type(p)), self.assertRaises(ValueError):
                s.binary_pair(r,c,y,p,.5)
        r,c,y=self.pair((0,0),(3.,4.))
        for p in ((.2,.3),(.3,-1.),(.1,math.nan),(.5,),[.5,.25]):
            with self.assertRaises(ValueError):
                s.nested_pair(r,c,y,p,(.5,.25))
        with self.assertRaises(ValueError):
            s.binary_pair(r,c,y,.2,.3)
        r,c,y=self.pair((0,0),(4.,5.))
        with self.assertRaises(ValueError):
            s.nested_pair(r,c,y,(.4,.2),(.4,.2))

    def test_exact_count_explicit_overflow_and_equal_pair(self):
        r,c,y=self.pair((1,))
        ref=exact(r,(.4,.3,.2,.1)) # last class >=3
        can=exact(c,(.2,.4,.3,.1))
        z=s.exact_count_pair(ref,can,y)
        self.assertFalse(z['overflow_hit'])
        self.assertAlmostEqual(z['delta_log_nats'],math.log(.4/.3))
        for n in (3,8,1_000_000):
            z=s.exact_count_pair(ref,can,replace(y,counts=(n,)))
            self.assertTrue(z['overflow_hit'])
            self.assertEqual(z['delta_log_nats'],0.)
            self.assertAlmostEqual(z['reference_log'],math.log(.1))
        with self.assertRaises(ValueError):
            s.exact_count_pair(ref,exact(c,(.2,.8)),y)

    def test_exact_count_no_invented_floor_for_true_zero(self):
        r,c,y=self.pair((4,))
        a=exact(r,(.2,.8,0.))
        b=exact(c,(.4,.6,0.))
        z=s.exact_count_pair(a,b,y)
        self.assertIsNone(z['delta_log_nats'])
        self.assertTrue(z['reference_impossible'] and z['candidate_impossible'])
        self.assertEqual(z['reference_log'],-math.inf)
        b=exact(c,(.4,.5,.1))
        self.assertEqual(s.exact_count_pair(a,b,y)['delta_log_nats'],math.inf)

    def test_reject_non_native_mass_guesses_and_bad_tail(self):
        r,c,y=self.pair()
        for kind in ('barPercentages','poisson_of_mean','quantile_interpolation','exceedance'):
            with self.assertRaises(ValueError):
                s.ExactCountMass(r,2,(.4,.3,.3),kind,True)
        for p,k,auth in [((.4,.4),2,True),((.4,.3,.2),2,True),
                         ((.4,.3,.3),2,False),((.4,-.3,.9),2,True),
                         ((.4,.3,math.nan),2,True),((.4,.3,.3),True,True),
                         ((.4,.3,.3),1,True),((1.,),0,True)]:
            with self.assertRaises(ValueError):
                s.ExactCountMass(r,k,p,s.EXACT_MASS_KIND,auth)

    def test_quantile_and_interval_score(self):
        r,c,y=self.pair((12,))
        out=s.quantile_pair(r,c,y,(1,5,10),(4,10,12))
        self.assertEqual(out['levels'],(.025,.5,.975))
        self.assertEqual(out['reference']['interval_score_95'],89.)
        self.assertEqual(out['candidate']['interval_score_95'],8.)
        self.assertFalse(out['reference']['interval_covered'])
        self.assertTrue(out['candidate']['interval_covered'])
        self.assertAlmostEqual(out['reference']['mean_pinball'],
                               (.025*11+.5*7+.975*2)/3)
        self.assertGreater(out['delta_mean_pinball_lower_better'],0)
        self.assertEqual(out['delta_interval_lower_better'],81.)
        z=s.quantile_pair(r,c,replace(y,counts=(0,)),(2,3,4),(0,0,0))
        self.assertEqual(z['reference']['interval_score_95'],82.)
        self.assertEqual(z['candidate']['interval_score_95'],0.)
        self.assertNotIn('delta_log_nats',out)
        for v in ((2,1,3),(-1,-1,-1),(0,0,math.inf),(0,1,1.5),(0,1,True),
                  (0,1,2**53),(0,1),[0,1,2]):
            with self.assertRaises(ValueError):
                s.quantile_pair(r,c,y,v,(0,1,2))

    def test_expected_count_large_near_equal_stable_delta(self):
        n=10**12
        r,c,y=self.pair((n,))
        v=s.expected_count_pair(r,c,y,float(n),float(n+1))
        self.assertAlmostEqual(v["delta_quasi"],-0.5/n,delta=1e-23)
        self.assertLess(v["delta_quasi"],0)

    def test_expected_count_quasi_distinct_from_ll(self):
        r,c,y=self.pair((2,))
        z=s.expected_count_pair(r,c,y,1.,2.)
        self.assertAlmostEqual(z['delta_quasi'],2*math.log(2)-1.)
        self.assertNotIn('delta_log_nats',z)
        self.assertEqual(s.expected_count_pair(r,c,y,0.,0.)['delta_quasi'],None)
        self.assertEqual(s.expected_count_pair(r,c,replace(y,counts=(0,)),0.,1.)['reference_quasi'],0.)
        for v in (-1.,math.inf,True,10**999):
            with self.assertRaises(ValueError):
                s.expected_count_pair(r,c,y,v,2.)

    def test_poisson_mixture_reversal(self):
        r,c,y=self.pair()
        # Both true mixture and substituted Poisson have mean 5 but vastly
        # different quiet probabilities; ranking actually reverses.
        mixture_p0=(math.exp(-.1)+math.exp(-9.9))/2
        false_p0=math.exp(-5.)
        can=exact(c,(.1,.9))
        z=s.exact_count_pair(exact(r,(mixture_p0,1-mixture_p0)),can,y)
        fake=s.exact_count_pair(exact(r,(false_p0,1-false_p0)),can,y)
        self.assertLess(z['delta_log_nats'],0.)
        self.assertGreater(fake['delta_log_nats'],0.)
        self.assertAlmostEqual(math.exp(z['delta_log_nats']),.1/mixture_p0)
        self.assertGreater(math.exp(fake['delta_log_nats']),14.)

    def test_summary_nonidentifiability(self):
        # These two invented PMFs have identical P(N>=1), .025, .5, .975
        # quantiles, but radically different mass at the observed count 2.
        a=(.1,.4,.45,.05)
        b=(.1,.4,0.,.5)
        def summary(p):
            cdf=np.cumsum(p)
            return (1-p[0],tuple(int(np.searchsorted(cdf,t)) for t in s.QUANTILE_LEVELS))
        self.assertEqual(summary(a),summary(b))
        r,c,y=self.pair((2,))
        z=s.exact_count_pair(exact(r,a+(0.,)),exact(c,b+(0.,)),y)
        self.assertEqual(z['reference_log'],math.log(.45))
        self.assertEqual(z['candidate_log'],-math.inf)
        self.assertEqual(z['delta_log_nats'],-math.inf)

    def test_metadata_target_mismatch_fails_closed(self):
        r,c,y=self.pair()
        for change in (dict(start_ms=2_000_001),dict(end_ms=3_000_001),
                       dict(verify_by_ms=4_000_001),dict(native_cells=('other',)),
                       dict(region_sha256='f'*64),dict(min_depth_km=-9.),
                       dict(max_depth_km=51.),dict(thresholds=(4.,)),
                       dict(magnitude_basis='ML'),dict(rounding_half_width=.0),
                       dict(reporting_population='different'),
                       dict(excluded_aliases_sha256='f'*64)):
            other=replace(c,target=replace(c.target,**change))
            with self.assertRaises(ValueError):
                s.binary_pair(r,other,y,.4,.5)
        with self.assertRaises(ValueError):
            s.binary_pair(r,replace(c,decision_ms=1_000_001),y,.4,.5)
        with self.assertRaises(ValueError):
            s.binary_pair(r,c,labels(target((4.,))),.4,.5)

    def test_common_original_receipt_and_information_set(self):
        r,c,y=self.pair()
        # A later decision would give the candidate post-publication access;
        # a valid standalone receipt is not enough to establish a matched pair.
        with self.assertRaises(ValueError):
            s.binary_pair(replace(r,receipt_ms=r.decision_ms-1),c,y,.4,.5)
        for change in (dict(information_set_sha256='8'*64),
                       dict(information_cutoff_ms=c.information_cutoff_ms-1)):
            with self.assertRaises(ValueError):
                s.binary_pair(r,replace(c,**change),y,.4,.5)
        self.assertEqual(s.binary_pair(r,replace(c,receipt_ms=c.decision_ms-1),y,.4,.4)
                         ['delta_log_nats'],0.)

    def test_native_geometry_and_magnitude_guards(self):
        t=target()
        for change in (dict(native_cells=()),dict(native_cells=('x','x')),
                       dict(native_cells=['x']),dict(region_sha256='missing'),
                       dict(excluded_aliases_sha256='f'*63),
                       dict(min_depth_km=60.),dict(max_depth_km=math.nan),
                       dict(thresholds=(3.,3.)),dict(thresholds=(4.,3.)),
                       dict(thresholds=(math.inf,)),dict(thresholds=(True,)),
                       dict(rounding_half_width=.5),dict(magnitude_basis=''),
                       dict(reporting_population=''),dict(outcome_measure='shaking_intensity'),
                       dict(time_rule='closed'),dict(depth_rule='exclusive'),
                       dict(magnitude_rule='>'),dict(end_ms=t.start_ms),
                       dict(verify_by_ms=t.end_ms-1)):
            with self.assertRaises(ValueError):
                replace(t,**change)

    def test_provenance_and_issue_clocks_fail_closed(self):
        r,c,y=self.pair()
        for change in (dict(authenticated=False),dict(authenticated=1),
                       dict(source_binding_sha256='unknown'),dict(information_set_sha256='unknown'),
                       dict(information_cutoff_ms=r.decision_ms),
                       dict(information_cutoff_ms=r.latest_input_ms-1),dict(decision_ms=True),
                       dict(decision_ms=-1),dict(latest_input_ms=r.decision_ms),
                       dict(latest_input_ms=r.receipt_ms+1),dict(receipt_ms=r.decision_ms+1),
                       dict(decision_ms=r.target.start_ms-s.LEAD_MS+1)):
            with self.assertRaises(ValueError):
                replace(r,**change)
        ok=replace(r,decision_ms=r.target.start_ms-s.LEAD_MS,
                   receipt_ms=r.target.start_ms-s.LEAD_MS)
        self.assertEqual(ok.receipt_ms,ok.decision_ms)
        for change in (dict(authenticated=False),dict(authenticated=1),
                       dict(label_binding_sha256='bad'),dict(asof_ms=y.asof_ms+1),
                       dict(asof_ms=y.asof_ms-1),dict(counts=(-1,)),dict(counts=(True,)),
                       dict(counts=(1.0,)),dict(counts=(2**53,)),dict(counts=(0,0))):
            with self.assertRaises(ValueError):
                replace(y,**change)
        r,c,y=self.pair((2,1),(3.,4.))
        with self.assertRaises(ValueError):
            replace(y,counts=(1,2))

    def test_spatial_allocation_mass_cannot_improve_region_count(self):
        from forecast_v5113.completeness import CountPrediction
        from forecast_v5114.joint import JointPrediction
        count=CountPrediction(3.,2.,1.)
        a=JointPrediction(count,(.5,.5))
        b=JointPrediction(count,(.8,.2))
        self.assertEqual(a.regional_mean,b.regional_mean)
        self.assertAlmostEqual(math.fsum(a.cell_means),math.fsum(b.cell_means))
        for n in range(8):
            # Marginalize all possible disjoint-cell allocations at fixed total.
            ma=math.fsum(math.exp(a.log_probability((j,n-j))) for j in range(n+1))
            mb=math.fsum(math.exp(b.log_probability((j,n-j))) for j in range(n+1))
            self.assertAlmostEqual(ma,mb,places=14)
            self.assertAlmostEqual(ma,math.exp(count.log_probability(n)),places=14)


if __name__=='__main__':
    unittest.main()
