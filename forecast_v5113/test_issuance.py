"""Synthetic causal and score checks; no catalogs or target files."""
import unittest
from dataclasses import replace
import numpy as np
from forecast_v5113 import issuance as i


def f(t, cells=("left","right")):
    rates = np.tile([1.,2.],(6,1))
    rates[0]=[4.,.5]
    return i.Forecast(t,t,t+10,t-1,cells,rates)


class IssuanceTest(unittest.TestCase):
    def test_integrated_quiet_and_multinomial(self):
        x=np.array([2.,3.])
        self.assertEqual(i.integrated_ll(x,[0,0]),-5)
        for y in (np.array([2,3]),np.array([10,0]),np.array([0,0])):
            self.assertAlmostEqual(i.integrated_ll(x,y),i.independent_ll(x,y),places=12)
        with self.assertRaises(ValueError):
            i.integrated_ll(x,[1.5,2])

    def test_unsigned_count_wrap_and_nonfinite_score_rejected(self):
        maximum=np.iinfo(np.int64).max
        self.assertEqual(i.target_counts(np.array([maximum],dtype=np.uint64),1)[0],maximum)
        with self.assertRaises(ValueError):
            i.target_counts(np.array([2**63],dtype=np.uint64),1)
        with self.assertRaises(ValueError):
            i.integrated_ll([1e308,1e308],[0,0])

    def test_finite_cells_with_overflowing_exposure_rejected(self):
        current=replace(f(30),rates=np.full((6,2),1e308))
        with self.assertRaises(ValueError):
            i.forecast(current,[])
        # Here each mean cell is finite but total exposure is infinite.
        current=replace(f(30,cells=tuple(range(100))),rates=np.full((6,100),1e307))
        with self.assertRaises(ValueError):
            i.forecast(current,[])

    def test_strict_release_excludes_tied_and_future_values(self):
        current=f(30)
        a=i.forecast(current,[i.Closed(f(0),30,object()),i.Closed(f(10),31,object())])
        np.testing.assert_allclose(a["candidate"],a["equal"])
        self.assertEqual(a["prior_releases"],0)
        b=i.forecast(current,[i.Closed(f(0),29,np.array([20,0]))])
        self.assertGreater(b["weights"][0],1/6)
        self.assertEqual(b["prior_releases"],1)

    def test_floor_and_count_matched_ablation(self):
        z=i.forecast(f(100),[i.Closed(f(0),10,np.array([100,0]))])
        self.assertTrue((z["weights"]>=.5/6).all())
        self.assertAlmostEqual(z["weights"].sum(),1)
        self.assertAlmostEqual(z["count_matched"].sum(),z["equal"].sum())
        np.testing.assert_allclose(z["candidate"]/z["candidate"].sum(),
                                   z["count_matched"]/z["count_matched"].sum())

    def test_latest_eight_by_issue_not_release_order(self):
        h=[i.Closed(f(t),t+10,np.array([3,1])) for t in range(0,100,10)]
        a=i.forecast(f(110),h[::-1])
        b=i.forecast(f(110),h[-8:])
        self.assertEqual(a["prior_releases"],8)
        np.testing.assert_allclose(a["candidate"],b["candidate"])

    def test_invalid_clocks_cells_overlap_and_release(self):
        cur=f(30)
        bad=[i.Closed(f(30),40,[1,2]),i.Closed(f(0),5,[1,2]),
             i.Closed(f(0,("right","left")),20,[1,2])]
        for x in bad:
            with self.assertRaises(ValueError):
                i.forecast(cur,[x])
        with self.assertRaises(ValueError):
            i.forecast(cur,[i.Closed(f(0),12,[1,2]),i.Closed(f(2),15,[1,2])])
        with self.assertRaises(ValueError):
            i.forecast(replace(cur,source_stamp=30),[])
        with self.assertRaises(ValueError):
            i.forecast(replace(cur,cells=("left","left")),[])
        with self.assertRaises(ValueError):
            i.forecast(replace(cur,rates=np.zeros((6,2))),[])

    def test_duplicate_issue(self):
        x=i.Closed(f(0),15,[1,2])
        with self.assertRaises(ValueError):
            i.forecast(f(30),[x,x])


if __name__=="__main__":
    unittest.main()
