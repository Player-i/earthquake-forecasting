import tempfile, unittest, math
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
from forecast_v5105.prepare import read_grid,allocation,group,blocked_cell,U
from forecast_v5104.ndk import Event

def fixture(p,duplicate=False):
    with p.open("w") as o:
        for x,y in [(50,-20),(51,-20),(34,39)]:
            for k in range(31):
                lo=5.95+k/10;hi=lo+.1
                s=f"{x} {x+1} {y} {y+1} 0 70 {lo:.2f} {hi:.2f} {1+k} 1\n";o.write(s)
                if duplicate and k==0:o.write(s)
    return p

class TestPrepare(unittest.TestCase):
    def test_geometry_marks_and_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            g=read_grid(fixture(Path(d)/"grid"))
        self.assertEqual(g.mask,{(50*U,-20*U),(51*U,-20*U)})
        self.assertEqual(len(g.p),62)
        self.assertAlmostEqual(sum(g.p.values()),1)
        t=datetime(2024,11,1,tzinfo=timezone.utc)
        self.assertEqual(g.key(Event("X",t,50,-20,0,5.95)),(50*U,-20*U,0))
        self.assertEqual(g.key(Event("X",t,50,-20,69.99,9.5)),(50*U,-20*U,30))
        self.assertIsNone(g.key(Event("X",t,50,-20,70,8.0)))
        self.assertIsNone(g.key(Event("X",t,50,-20,5,5.9499)))
    def test_dup_rejected(self):
        with tempfile.TemporaryDirectory() as d,self.assertRaises(ValueError):
            read_grid(fixture(Path(d)/"grid",True))
    def test_fixed_allocation_and_ablation(self):
        a=(0,0,0);b=(20*U,0,0); p={a:.6,b:.4}
        z=allocation(p,U,Counter({a:1,b:3}))
        self.assertAlmostEqual(z["candidate"][a],.425)
        self.assertAlmostEqual(z["quarter"][a],.5125)
        self.assertAlmostEqual(sum(z["candidate"].values()),1)
        self.assertEqual(z["baseline"],p)
    def test_closed_touch(self):
        self.assertTrue(blocked_cell(122*U,25*U,U))
