import tempfile, unittest
from datetime import date
from pathlib import Path
import h5py
from forecast_v588.audit import inspect_structure


class TestMetadata(unittest.TestCase):
    def test_valid_and_missing(self):
        with tempfile.TemporaryDirectory() as t:
            with h5py.File(Path(t)/"test.h5","w") as f:
                f.create_dataset("2017/1/1_1_2017",shape=(3,10),dtype="f8")
                f.create_dataset("2017/1/1_3_2017",shape=(5,10),dtype="f4")
                d=inspect_structure(f,date(2017,1,1),date(2017,1,3),1)
                self.assertEqual(d["missing_days"],["2017-01-02"])
                self.assertEqual(d["available_days"],2)
                with self.assertRaises(ValueError):
                    inspect_structure(f,date(2017,1,1),date(2017,1,3),0)
    def test_bad_shape(self):
        with tempfile.TemporaryDirectory() as t:
            with h5py.File(Path(t)/"test.h5","w") as f:
                f.create_dataset("2017/1/1_1_2017",shape=(2,9),dtype="f8")
                with self.assertRaises(ValueError):
                    inspect_structure(f,date(2017,1,1),date(2017,1,1),0)
    def test_external_link(self):
        with tempfile.TemporaryDirectory() as t:
            with h5py.File(Path(t)/"test.h5","w") as f:
                f["external"]=h5py.ExternalLink("other.h5","/")
                with self.assertRaises(ValueError):
                    inspect_structure(f,date(2017,1,1),date(2017,1,1),0)
    def test_duplicate_date(self):
        with tempfile.TemporaryDirectory() as t:
            with h5py.File(Path(t)/"test.h5","w") as f:
                f.create_dataset("2017/1/1_1_2017",shape=(2,10))
                f.create_dataset("2017/2/1_1_2017",shape=(2,10))
                with self.assertRaises(ValueError):
                    inspect_structure(f,date(2017,1,1),date(2017,1,1),0)
