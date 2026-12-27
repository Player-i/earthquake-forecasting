"""Generate reusable local prediction panels from the frozen V5.4 pipeline."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from forecast_v54 import benchmark as parent
from forecast_v5.run import digest, verify_inputs

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/v5.4/benchmark"
COLUMNS = ("t", "la", "lo", "ev", "is_target", "L")
CATALOG = ("t", "la", "lo", "m", "mc")


def check_sources():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    for files, folder in ((manifest["sources"], parent.ROOT), (manifest["outputs"], ARCHIVE)):
        for path, known in files.items():
            if digest(folder / path) != known:
                raise ValueError(f"V5.4 checksum mismatch for {path}")


def prepare(work, directory, name):
    """Expensive step. All subsequent corrections can share the same panel."""
    check_sources()
    verify_inputs(work)
    data, plain, local = parent.fit_bases(work, name)
    base = parent.make_base(data, plain)
    train = parent.rows(base, data["T_train"], data["T_test"], 3., 103)
    test = parent.rows(base, data["T_test"], data["T_end"], 5., 104)
    mult, _ = parent.fit_all(name, base, train, test)
    del train
    cells = dict(regional=parent.event_logs(base),
                 adaptive=parent.event_logs(parent.adaptive.AdaptiveBase(data, local)))
    return pack(directory, data, base, local, test, cells, mult)


def pack(directory, data, base, local, test, cells, mult):
    """Also accepts in-memory predictions from an existing V5.4 run."""
    name = data["name"]
    blocks, _ = parent.evaluate(data, base, local, test, cells, mult)
    # Precompute exact daily integrals. A forecasting rule must select only
    # those for days that have ended before the query. Never learn from L.
    edges = np.arange(np.floor(data["T_test"]) - 60, np.ceil(data["T_end"]) + 1)
    arrays = dict(days=edges[:-1], expected=base.expected_region(edges))
    for prefix, values, keys in (("query", test, COLUMNS), ("mult", mult, mult),
                                 ("block", blocks, blocks.columns.drop("dataset"))):
        arrays.update({f"{prefix}_{k}": np.asarray(values[k]) for k in keys})
    arrays.update({f"base_{k}": np.asarray(getattr(base, k)) for k in CATALOG})
    if any(a.dtype.hasobject or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Expected finite numeric arrays")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    path.with_suffix(".sha256").write_text(digest(path) + "\n")
    return path


def read(directory, name):
    """Use only locally generated panels. Recheck matches with the published run."""
    path = directory / f"{name}.npz"
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Corrupt panel for {name}")
    with np.load(path, allow_pickle=False) as src:
        def take(prefix):
            return {k.removeprefix(prefix): src[k] for k in src if k.startswith(prefix)}
        frame = pd.DataFrame(take("query_"))
        base = SimpleNamespace(**take("base_"))
        blocks = pd.DataFrame(take("block_"))
        blocks.insert(0, "dataset", name)
        mult = take("mult_")
        days, expected = src["days"], src["expected"]
    archived = pd.read_csv(ARCHIVE / "blocks.csv")
    archived = archived[archived.dataset == name].reset_index(drop=True)
    if not blocks.iloc[:, :4].equals(archived.iloc[:, :4]):
        raise ValueError(f"Changed benchmark windows or targets for {name}")
    drift = float(np.max(np.abs((blocks.iloc[:, 4:] - archived.iloc[:, 4:]).to_numpy())))
    if not np.isfinite(drift):
        raise ValueError("Invalid parent score")
    return SimpleNamespace(name=name, base=base, frame=frame, mult=mult, blocks=blocks,
                           days=days, expected=expected, drift=drift, sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=parent.npp.DATASETS, default=parent.npp.DATASETS)
    args = parser.parse_args()
    for task in args.tasks:
        print(prepare(os.environ["QUAKE_WORKDIR"], args.cache, task), flush=True)
