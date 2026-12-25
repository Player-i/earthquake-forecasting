"""Refit ETAS at both panel boundaries, then forecast without further fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from forecast_external import transfer
from forecast_v52 import catalog
from . import report

NAME = "SCEDC_30"
PARENT = transfer.parent


def training(data, start):
    """Physically exclude all reports from the new scoring period."""
    end_time = pd.Timestamp(data["aux"]) + pd.Timedelta(days=float(start))
    mask = data["t"] < start
    frame = pd.DataFrame({"time": data["time"][mask], "latitude": data["la"][mask],
                          "longitude": data["lo"][mask], "magnitude": data["m"][mask]})
    if not (frame.time < end_time).all() or not frame.time.is_monotonic_increasing:
        raise ValueError("Inconsistent fit dates")
    return frame, str(end_time)


def refit(data, start):
    frame, cutoff = training(data, start)
    cfg = dict(data["cfg"], timewindow_end=cutoff)
    spec = dict(cfg=cfg, poly_xy=data["poly_xy"])
    regional = catalog.uniform_fit(spec, frame)
    meta = catalog.settings(NAME, "adaptive_")
    # The adaptive fitter reloads a CSV. Give it only the filtered history.
    with TemporaryDirectory() as out:
        path = Path(out) / PARENT.npp.REPO_REL / "Datasets/SCEDC/SCEDC_catalog.csv"
        path.parent.mkdir(parents=True)
        cfg["fn_catalog"] = "../../Datasets/SCEDC/SCEDC_catalog.csv"
        frame.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S.%f")
        adaptive = catalog.adaptive.fit_adaptive(
            out, spec, cutoff, meta["chosen_k"], meta["chosen_floor_km"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    count = int((frame.time >= pd.Timestamp(cfg["timewindow_start"])).sum())
    if adaptive["n_t"] != count or adaptive["n_nan"] or max(
            adaptive["iterations"], regional["iterations"]) >= 500:
        raise ValueError("Failed or incomplete ETAS fit")
    info = dict(fit_end_exclusive=cutoff, max_origin=str(frame.time.max()),
                fit_reports=count, auxiliary=len(frame)-count, csv_sha256=digest,
                regional=regional, adaptive={k: adaptive[k] for k in
                                            ("theta", "k", "floor", "m_ref", "iterations")})
    return regional, adaptive, info


def score(data, edges):
    start, end = edges[0], edges[-1]
    plain, adaptive, info = refit(data, start)
    test = np.flatnonzero((data["t"] >= start) & (data["t"] < end))
    view = dict(data, T_test=start, T_end=end, test_idx=test)
    ids = np.searchsorted(edges, data["t"][test], side="right") - 1
    n = np.bincount(ids, minlength=len(edges)-1)
    out = pd.DataFrame(dict(dataset=NAME, start=edges[:-1], end=edges[1:], events=n))
    bases = (PARENT.make_base(view, plain), catalog.adaptive.AdaptiveBase(view, adaptive))
    for field, base in zip(report.BASES, bases, strict=True):
        logs, check = PARENT.event_logs(base)
        info[field + "_quadrature"] = check
        mass = base.expected_region(edges)
        reward = np.bincount(ids, weights=logs, minlength=len(n))
        out[field] = reward - mass
        out[field+"_exposure"] = mass
    return out, info


def run(work, archive, output):
    transfer.model.transfer.inputs(work)
    with TemporaryDirectory() as scratch:
        old, _ = catalog.prepare(work, scratch, NAME)
    data = transfer.extend(old, archive)
    later = transfer.boundaries(data)
    earlier = np.r_[np.arange(old["T_end"], later[0], 30.), later[0]]
    panels, metadata = [], []
    for edges in (earlier, later):
        print("ETAS fit ending before day", edges[0], flush=True)
        panel, info = score(data, edges)
        panels.append(panel)
        metadata.append(info)
    rows = pd.concat(panels, ignore_index=True)
    report.adjust(rows)
    summary = report.summarize(rows)
    output.mkdir(parents=True, exist_ok=False)
    rows.to_csv(output / "blocks.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    meta = dict(fits=metadata, inputs=report.digests(report.INPUTS),
                outputs=report.digests([output/"blocks.csv", output/"summary.csv"]),
                sources=report.digests([Path(__file__), Path(report.__file__),
                                        Path(__file__).with_name("PROTOCOL.md")]))
    (output/"manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True,
                                                  allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    run(os.environ["QUAKE_WORKDIR"], args.archive, args.output)
