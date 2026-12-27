"""Read an archived USGS forecast_data.json catalog using exact Python integers.

Source OpenSHA opensha-oaf 287978f775f757f43da83e3bc6b7e4b621189c74,
aafs/ForecastCatalog.java and rj/{CompactEqkRupList,USGS_AftershockForecast}.java.
"""
import math
from typing import NamedTuple


class Shock(NamedTuple):
    time: int
    mag: float
    lat: float
    lon: float
    depth: float


def unpack(xyz, mt):
    if any(type(x) is not int or not 0 < x < (1 << 63) for x in (xyz,mt)):
        raise ValueError('Missing or inexact packed integer')
    return Shock(((mt >> 15) & 0x3fffffffffff) - 0x200000000000,
                 ((mt & 0x7fff) - 0x4000)/1000,
                 ((xyz & 0x1fffff) - 0x100000)/10000,
                 (((xyz >> 21) & 0x7fffff) - 0x400000)/10000,
                 (((xyz >> 44) & 0x1ffff) - 0x4000)/100)


def read(d, forecast, update_ms):
    """Fail closed on unavailable data and mismatches. Do not read future outcomes."""
    cat, result = d['catalog'], d['results']
    n = result['catalog_eqk_count']
    if type(n) is not int or n < 0 or not result['catalog_result_avail']:
        raise ValueError('Missing catalog')
    start = min(w['timeStart'] for w in forecast['forecast'])
    if not (result['catalog_start_time'] <= result['catalog_end_time'] <=
            d['creation_time_millis'] <= update_ms <= start):
        raise ValueError('Late release or unsupported chronology')
    version = cat['ForecastCatalog']
    if version == 45001 and cat['eqk_count'] == n:
        rows = [unpack(x, m) for x,m in zip(cat['lat_lon_depth_list'][:n],
                                             cat['mag_time_list'][:n], strict=True)]
    elif version in (45002,45003) and cat['aftershock_count'] == n:
        rows = [Shock(*(r[k] for k in Shock._fields)) for r in cat['aftershock_list']]
    else:
        raise ValueError('Unknown format or mismatched count')
    if len(rows) != n:
        raise ValueError('Short catalog')
    for r in rows:
        if (not all(math.isfinite(x) for x in r) or type(r.time) is not int or
                not result['catalog_start_time'] <= r.time <= result['catalog_end_time'] or
                not -90 <= r.lat <= 90 or not -360 <= r.lon <= 360):
            raise ValueError('Invalid or off-window row')
    for b in forecast['observations']:
        count = sum(r.time >= d['mainshock']['mainshock_time'] + 3 and
                    r.mag >= b['magnitude'] - .05 for r in rows)
        if count != b['count']:
            raise ValueError('Published observation mismatch')
    return rows
