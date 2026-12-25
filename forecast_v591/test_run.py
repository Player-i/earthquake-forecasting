import math, unittest
from collections import Counter
import numpy as np
from forecast_v591.run import grid_codes,native_rates,expected_keys,likelihood,summarize,target_bin,NBIN
class Tests(unittest.TestCase):
    def setUp(self):
        self.grid={(-1200,350),(-1199,350)}
        self.codes=grid_codes(self.grid)
        self.arr=np.array([(x,x+.1,35,35.1,0,30,3.95+m/10,(10. if m==50 else 4.05+m/10),.1,1)
            for x in (-120.,-119.9) for m in range(NBIN)])
    def test_shuffled_grid(self):
        rates=native_rates(self.arr[::-1],self.codes)
        self.assertEqual(len(rates),2*NBIN)
    def test_native_contract(self):
        for col,bad in ((0,-120.01),(5,31),(6,3.94),(8,-1),(9,0),(9,2)):
            a=self.arr.copy();a[0,col]=bad
            with self.assertRaises(ValueError):native_rates(a,self.codes)
        with self.assertRaises(ValueError):native_rates(np.vstack((self.arr,self.arr[0])),self.codes)
        with self.assertRaises(ValueError):native_rates(self.arr[1:],self.codes)
    def test_sentinel(self):
        a=self.arr.copy();a[50,7]=9.05
        with self.assertRaises(ValueError):native_rates(a,self.codes)
        a=self.arr.copy();a[0,7]=10.
        with self.assertRaises(ValueError):native_rates(a,self.codes)
    def test_joint(self):
        vals=native_rates(self.arr,self.codes);keys=expected_keys(self.codes)
        row=likelihood(vals,Counter({keys[0]:2,keys[1]:1}),keys)
        self.assertAlmostEqual(row["delta"],3*math.log(.95)+.05*len(vals)*.1)
        self.assertAlmostEqual(row["joint_candidate"]-row["joint_baseline"],row["delta"])
        self.assertEqual(likelihood(vals,Counter(),keys,c=1)["delta"],0.)
    def test_uncovered(self):
        vals=native_rates(self.arr,self.codes);keys=expected_keys(self.codes);vals[0]=0
        with self.assertRaises(ValueError):likelihood(vals,Counter({keys[0]:1}),keys)
    def test_boundary(self):
        self.assertEqual(target_bin(35,-120,0,3.95,self.grid),expected_keys(self.codes)[0])
        self.assertEqual(target_bin(35,-120,0,9.05,self.grid),expected_keys(self.codes)[50])
        self.assertEqual(target_bin(35,-120,0,11.,self.grid),expected_keys(self.codes)[50])
        self.assertIsNone(target_bin(35,-120,30,3.95,self.grid))
    def test_bootstrap(self):
        vals=native_rates(self.arr,self.codes);keys=expected_keys(self.codes)
        # Missing-day mask is passed in, not replaced by dashboard mask.
        rr={0:likelihood(vals,Counter({keys[0]:2}),keys),8:likelihood(vals,Counter(),keys)}
        a=summarize(rr);self.assertEqual(a["available_days"],2)
        self.assertEqual(a["active_days"],1)
        self.assertAlmostEqual(a["delta_nats"],a["active_delta_nats"]+a["quiet_delta_nats"])
        self.assertEqual(a["reports"],2)
if __name__=="__main__":unittest.main()
