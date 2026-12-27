import unittest
import numpy as np
from forecast_v590.diagnose import summarize,residual
class Tests(unittest.TestCase):
    def test_residual(self):
        v=np.array([-120.,-119.9],dtype=np.float32).astype(float)
        self.assertEqual(residual(v,10)["over_v589_tolerance"],0)
        self.assertEqual(residual(v,10,.05)["over_v589_tolerance"],2)
    def test_replay(self):
        geom=np.array([[-120,-119.9,35,35.1,0,30,3.95+m/10,4.05+m/10] for m in range(51)])
        flag=np.ones(51)
        s=summarize(geom,flag,{(-1200,350)})
        self.assertTrue(s["geometry_replay"]["geometry_gate_passed_with_synthetic_rates"])
        geom[:,0]+=.01
        s=summarize(geom,flag,{(-1200,350)})
        self.assertFalse(s["geometry_replay"]["geometry_gate_passed_with_synthetic_rates"])
        self.assertEqual(s["geometry_replay"]["error"],"off-lattice native geometry")
        self.assertEqual(s["geometry_columns"]["lon_min"]["lattice_expected"]["over_v589_tolerance"],51)
if __name__=="__main__":unittest.main()
