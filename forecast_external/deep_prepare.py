"""Export matched SCEDC inputs. Only --archive enables assessment output."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from forecast_v52.catalog import prepare
from forecast_v59.run import inputs


def history(work):
    inputs(work)
    with TemporaryDirectory() as tmp:
        data, _ = prepare(work, tmp, 'SCEDC_30')
    return data


def write_train(data, output):
    stop = data['T_test']
    train = data['t'] < stop
    xy = np.column_stack([data['lo'], data['la']])
    np.savez(output, t=data['t'][train], xy=xy[train],
             split=[data['T_train'], data['T_val'], stop])


def write_panel(old, archive, output):
    from forecast_external.transfer import boundaries, extend, prior
    from forecast_v52.queries import snap, resolution

    data = extend(old, archive)
    old_blocks, _ = prior(data['name'])
    later = boundaries(data)
    edges = np.r_[old_blocks.start.to_numpy(), later]
    if old_blocks.end.iloc[-1] != later[0] or (np.diff(edges) <= 0).any():
        raise ValueError('Noncontiguous assessment windows')
    np.testing.assert_array_equal(np.diff(np.searchsorted(data['t'], edges))[:74],
                                  old_blocks.events)
    xy = np.column_stack([data['lo'], data['la']])
    window = data['t'] >= edges[0]
    if np.any(data['t'] >= edges[-1]):
        raise ValueError('Report past closing time')
    # The SCEDC region is a rectangle. Other polygons need different integrals.
    from shapely.geometry import box
    if not data['poly'].equals(box(32., -122., 37., -114.)):
        raise ValueError('Unrecognized SCEDC polygon')
    domain = np.array([[-122., 32.], [-114., 37.]])
    step = resolution(data['name'])
    cells = snap(xy[window], step)
    np.savez(output, t=data['t'], xy=xy, edges=edges,
             bounds=domain, cells=cells, step=step,
             split=[old['T_train'], old['T_val'], old['T_test']])


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('work', type=Path)
    args.add_argument('output', type=Path)
    args.add_argument('--archive', type=Path)
    par = args.parse_args()
    data = history(par.work)
    if par.archive is None:
        write_train(data, par.output)
    else:
        write_panel(data, par.archive, par.output)
