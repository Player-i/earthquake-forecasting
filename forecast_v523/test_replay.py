from types import SimpleNamespace
import pytest
from . import decoder, replay


def test_strict_pre_start_index():
    for stamp in [49,100,101]:
        with pytest.raises(ValueError,match="late_index"):
            replay.features(SimpleNamespace(index_time=stamp, update_time=50,t0=100), None,None)


def test_decode_and_reject_late_release():
    t = 1753980144000
    mt = ((t+2**45)<<15) | (2**14+3000)
    xyz = (2**20+330000) | ((2**22-1170000)<<21) | ((2**14+300)<<44)
    assert decoder.unpack(xyz,mt) == (t,3.,33.,-117.,3.)
    raw = dict(catalog=dict(ForecastCatalog=45001,eqk_count=1,lat_lon_depth_list=[xyz],
                            mag_time_list=[mt]), creation_time_millis=t+10,
               mainshock=dict(mainshock_time=t-100),
               results=dict(catalog_result_avail=True,catalog_eqk_count=1,
                            catalog_start_time=t-100,catalog_end_time=t))
    f = dict(forecast=[dict(timeStart=t+200)],observations=[dict(magnitude=3,count=1)])
    assert len(decoder.read(raw,f,t+20)) == 1
    with pytest.raises(ValueError):
        decoder.read(raw,f,t+201)
    raw["results"]["catalog_end_time"] -= 1
    with pytest.raises(ValueError):
        decoder.read(raw,f,t+20)
