"""Geometry-lock tests with synthetic source-independent aggregate metadata."""
import copy
import unittest
from forecast_v598.prepare import validate_geometry
from forecast_v597.diagnose import summarize,hashset
from decimal import Decimal as D

def fake_geometry(cells):
    return {'all':set(cells),'active':set(cells),'all_bins':{(*c,0) for c in cells},
            'active_bins':{(*c,0) for c in cells},'terminal_values':{D('9.05'):len(cells)}}

class TestNativeRepair(unittest.TestCase):
    def setUp(self):
        self.c={(1,2),(3,4)}
        self.n={(1,2),(5,6)}
        self.p=fake_geometry(self.n)
        self.r=summarize(self.c,self.p,self.p)
        self.lock={'status':'geometry_diagnostic_complete','geometry_only':True,'rate_values_interpreted':False,
                   'calibration_payload_read':False,'target_payload_read':False,'assessment_score':None,**self.r}
    def v(self,lock=None,replay=None):
        validate_geometry(self.lock if lock is None else lock,self.r if replay is None else replay,
                          hashset(self.n),hashset(self.c),self.r['PPE']['native_active_vs_canonical'])
    def test_exact_common_native(self): self.v()
    def test_replay_changed(self):
        lock=copy.deepcopy(self.lock);lock['canonical']['cells']+=1
        with self.assertRaisesRegex(ValueError,'replay differs'):self.v(lock)
    def test_nonmatched_native_geometry(self):
        replay=summarize(self.c,self.p,fake_geometry({(1,2),(7,8)}));lock={**self.lock,**replay}
        with self.assertRaisesRegex(ValueError,'not exactly equal'):self.v(lock,replay)
    def test_target_provenance(self):
        lock={**self.lock,'target_payload_read':True}
        with self.assertRaisesRegex(ValueError,'provenance'):self.v(lock)
    def test_wrong_hash(self):
        with self.assertRaisesRegex(ValueError,'frozen repair geometry'):
            validate_geometry(self.lock,self.r,'wrong',hashset(self.c),self.r['PPE']['native_active_vs_canonical'])
