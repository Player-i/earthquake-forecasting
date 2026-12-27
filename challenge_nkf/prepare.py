"""Recreate the Deep-STPP panel, including past magnitudes for ST-NKF."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

import numpy as np


def export(work, archive, output):
    from forecast_external.deep_prepare import history, write_panel
    from forecast_external.transfer import extend

    old = history(work)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "common.npz"
        write_panel(old, archive, path)
        with np.load(path) as base:
            common = dict(base)
    data = extend(old, archive)
    np.testing.assert_array_equal(common["t"], data["t"])
    np.testing.assert_array_equal(common["xy"], np.c_[data["lo"], data["la"]])
    np.savez(output, **common, m=data["m"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    export(args.work, args.archive, args.output)
