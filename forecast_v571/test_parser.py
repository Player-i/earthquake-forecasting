"""Synthetic QuakeML regression tests; no external queries or data."""
from datetime import datetime, timezone

import pytest

from forecast_v571.audit import parse, magnitude_class

T0 = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
T1 = T0 + 60_000
REGION = (50, -179.99, 10, -5, 700)


def origin(i, agency, t='2022-01-01T00:00:00Z', lat=50, lon=-179.99, depth=100):
    return f'''<origin publicID="{i}">
      <time><value>{t}</value></time><latitude><value>{lat}</value></latitude>
      <longitude><value>{lon}</value></longitude><depth><value>{depth}</value></depth>
      <creationInfo><agencyID>{agency}</agencyID></creationInfo></origin>'''


def mag(i, oid, agency, val, typ='ML'):
    return f'''<magnitude publicID="{i}"><mag><value>{val}</value></mag>
      <originID>{oid}</originID><type>{typ}</type>
      <creationInfo><agencyID>{agency}</agencyID></creationInfo></magnitude>'''


def event(i, children, typ='earthquake', po='o', pm='m'):
    tag = f'<type>{typ}</type>' if typ is not None else ''
    return f'''<event publicID="{i}">{tag}<preferredOriginID>{po}</preferredOriginID>
      <preferredMagnitudeID>{pm}</preferredMagnitudeID>{children}</event>'''


def quakeml(*events):
    return ('<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2" '
            'xmlns="http://quakeml.org/xmlns/bed/1.2"><eventParameters publicID="ep">'
            + ''.join(events) + '</eventParameters></q:quakeml>').encode()


def run(*events):
    return parse(quakeml(*events), REGION, T0, T1)


def test_linkage_and_agency_ablation():
    e = event('e', origin('o', 'Neic') + mag('m', 'o', 'NEIC', 3.0, 'mb')
              + origin('o2', 'Aeic') + mag('m2', 'o2', 'aeic', 4.1)
              + mag('m3', 'o2', 'X', 7) + mag('m4', 'missing', 'aeic', 8))
    r = run(e)
    assert r['preferred_class'] == 1
    assert r['all_class'] == r['other_class'] == r['alternate_class'] == 2
    assert r['n_unresolved_magnitude_links'] == 2
    assert r['agency_counts'] == {'NEIC': 1, 'AEIC': 1}
    assert r['magtype_counts'] == {'mb': 1, 'ML': 1}
    assert r['agency_types'] == [('AEIC', 'ML'), ('NEIC', 'mb')]
    assert r['n_all_linked'] == r['n_all_in_cell'] == r['n_other_in_cell'] == 1


def test_preferred_pair_need_not_share_agency_but_must_link():
    r = run(event('e', origin('o', 'NEIC') + mag('m', 'o', 'AEIC', 4)))
    assert r['preferred_class'] == 2 and r['all_class'] == r['other_class'] == 0
    assert r['n_unresolved_preferred'] == 0
    r = run(event('e', origin('o', 'NEIC') + origin('o2', 'AEIC')
                  + mag('m', 'o2', 'AEIC', 4)))
    assert r['preferred_class'] == 0 and r['all_class'] == 2
    assert r['n_unresolved_preferred'] == 1


@pytest.mark.parametrize('agency', ['NEIC', 'usgs', 'Us', 'ISC'])
def test_explicit_agency_exclusion(agency):
    r = run(event('e', origin('o', agency) + mag('m', 'o', agency, 4)))
    assert r['all_class'] == 2 and r['other_class'] == 0
    assert r['n_other_linked'] == 0


def test_blank_agency_does_not_assert_alternate():
    r = run(event('e', origin('o', '') + mag('m', 'o', '', 4)))
    assert r['all_class'] == 0 and r['preferred_class'] == 2


@pytest.mark.parametrize('t,depth,lat,lon,cl', [
    ('2021-12-31T23:59:59.999999Z', 0, 50, -179.99, 0),
    ('2022-01-01T00:01:00Z', 0, 50, -179.99, 0),
    ('2022-01-01T00:00:59.999999Z', 0, 50, -179.99, 2),
    ('2021-12-31T19:00:00-05:00', 0, 50, -179.99, 2),
    ('2022-01-01T00:00:00Z', -5000, 50, -179.99, 2),
    ('2022-01-01T00:00:00Z', -5001, 50, -179.99, 0),
    ('2022-01-01T00:00:00Z', 700000, 50, -179.99, 2),
    ('2022-01-01T00:00:00Z', 700001, 50, -179.99, 0),
    ('2022-01-01T00:00:00Z', 0, 50, 179.99, 2),  # antimeridian
    ('2022-01-01T00:00:00Z', 0, 50.2, -179.99, 0),
    ('2022-01-01T00:00:00Z', 0, 50.08, -179.99, 2),
    ('not a date', 0, 50, -179.99, 0),
    ('2022-01-01T00:00:00Z', 'NaN', 50, -179.99, 0),
    ('2022-01-01T00:00:00Z', 0, 'Inf', -179.99, 0),
])
def test_original_cell_geometry_and_boundaries(t, depth, lat, lon, cl):
    r = run(event('e', origin('o', 'AEIC', t, lat, lon, depth) + mag('m', 'o', 'AEIC', 3.95)))
    assert r['all_class'] == r['preferred_class'] == r['other_class'] == cl


def test_unknown_and_excluded_event_types():
    r = run(event('blast', origin('o', 'AEIC') + mag('m', 'o', 'AEIC', 7), typ='quarry blast'),
            event('unknown', origin('o', 'AEIC') + mag('m', 'o', 'AEIC', 3), typ=None),
            event('not-reported', origin('o', 'AEIC') + mag('m', 'o', 'AEIC', 3), typ='not reported'))
    assert r['n_events'] == 3 and r['unknown_types'] == 2
    assert r['n_excluded_events'] == 1 and r['all_class'] == 1


def test_reject_missing_or_duplicate_ids_and_duplicate_root_elements():
    e = event('same', origin('o', 'AEIC') + mag('m', 'o', 'AEIC', 7))
    with pytest.raises(ValueError):
        run(e, e)
    with pytest.raises(ValueError):
        run(event('e', origin('o', 'AEIC') + origin('o', 'AEIC')))
    with pytest.raises(ValueError):
        parse(b'<quakeml/>', REGION, T0, T1)
    with pytest.raises(ValueError):
        parse(b'<quakeml><eventParameters/><eventParameters/></quakeml>', REGION, T0, T1)


def test_nonfinite_magnitude_does_not_assert_positive():
    r = run(event('e', origin('o', 'AEIC') + mag('m', 'o', 'AEIC', 'Inf')))
    assert r['all_class'] == 0 and r['n_invalid_magnitudes'] == 1
    with pytest.raises(ValueError):
        magnitude_class(float('nan'))

