"""Independent regression tests for class, agency and response guards."""
from forecast_v571.audit import parse, magnitude_class

def test_thresholds():
    assert [magnitude_class(x) for x in [2.949,2.95,3.949,3.95]] == [0,1,1,2]

def test_empty_and_wrong_root():
    import pytest
    assert parse(b'<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2"><eventParameters/></q:quakeml>',(0,0,10,-5,20),0,1000)["n_events"] == 0
    with pytest.raises(ValueError):
        parse(b'<html/>',(0,0,10,-5,20),0,1000)
