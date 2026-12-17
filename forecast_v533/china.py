"""CENC inputs for a delayed-parent comparison on the archived 2013–23 ledger.

The official joined M3 catalog defines the target stream. As in the
original delayed learner, smaller sources use the full CENC preprocessed
table and raw magnitudes from 1 inclusive to 2.95 exclusive. Only the
regional compensator and target cells restrict forecasts to the polygon.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

LEDGER = "30e84686af53e49a013c5f702d7c5717f2fff0ac36ab639c349c29059e55e52d"
REGIONAL = "aafd106f7a50aff1902e0911792b721e42e6e6b14db5b141001f688a79510c98"
SMALL = "ef2180be58176e0157e2e29a60d91fd3b7a5527d92ac5981dcd416a27470f93e"


def _checked(path, digest):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected CENC input {path.name}")
    return path


def reference(root: Path):
    raw = pd.read_csv(_checked(root/"ten/overseas/results/blocks.csv", LEDGER),
                      float_precision="round_trip")
    regional = pd.read_csv(_checked(root/"results/forecast_external/china/blocks.csv", REGIONAL),
                           float_precision="round_trip")
    cols = ["start","end","events","regional"]
    ref = regional[cols].copy()
    if (len(ref) != 134 or ref.events.sum() != 5627 or ref.start.iloc[0] != 15341
            or ref.end.iloc[-1] != 19358 or (ref.end <= ref.start).any()
            or not np.array_equal(ref.start.to_numpy()[1:], ref.end.to_numpy()[:-1])):
        raise ValueError("Unexpected CENC ledger calendar")
    # Both streams use the same forecasts, including the original scale
    # updated from completed blocks. They differ in exposure sampling.
    for draw, key in (("dense","learner"),("primary","second")):
        b = raw[(raw.model=="lag1") & (raw.draw==draw)].reset_index(drop=True)
        np.testing.assert_allclose(b[cols], ref[cols], atol=1e-8, rtol=0)
        if b.previous_mass.iloc[0]!=0 or not (b.previous_mass.iloc[1:]>0).all():
            raise ValueError("Invalid prior-block calibration history")
        scale = np.clip((200+b.events.cumsum()-b.events)/(200+b.previous_mass.cumsum()),.6,1.5)
        np.testing.assert_allclose(b.scale,scale,atol=1e-10,rtol=0)
        ref[key] = b.score
    if not np.isfinite(ref.to_numpy()).all():
        raise ValueError("Nonfinite CENC ledger")
    return ref


FILES = {
    "joined.csv": "d7793df844f54e5bdc3e1ce7453e942b756fc9597e3d2cfb60d7aa31d5f62381",
    "region.npy": "63b0c54f7f817a826c472bc0ae3c37a9f530f771424c32373f2180f870f2c7bb",
    "p30.json": "d7bc9300c7a4a7de433218a554551ed050e9e1affc20a08c96a3ac1c01347afe",
    "cfg.json": "bc8dfda15924e89221030bd389e7d94eb40203c703ba0eead21daf0d5a13583f",
}


def _joined(folder):
    from forecast_v52.catalog import order_ties
    from shapely.geometry import Polygon
    for path, expected in FILES.items():
        _checked(folder/path,expected)
    cfg = json.loads((folder/"cfg.json").read_text())
    par = json.loads((folder/"p30.json").read_text())
    xy = np.load(folder/"region.npy", allow_pickle=False)
    df = pd.read_csv(folder/"joined.csv", usecols=["Id", "time", "longitude", "latitude",
                                                  "magnitude"], parse_dates=["time"])
    df["magnitude"] = df.magnitude.round(1)
    aux, start, test, end = [pd.Timestamp(cfg[key]) for key in (
        "auxiliary_start", "timewindow_start", "timewindow_end", "testwindow_end")]
    day = pd.Timedelta(days=1)
    if (not df.Id.is_unique or not df.time.is_monotonic_increasing or df.time.min() < aux
            or df.time.max() >= end or df.magnitude.min() < 3.):
        raise ValueError("Unexpected CENC catalog")
    np.testing.assert_array_equal(np.searchsorted(df.time.to_numpy(), [start.to_datetime64(),
                                  test.to_datetime64()]), [6570, 17664])
    cfg["fn_catalog"] = "train.csv"
    ids = np.flatnonzero(df.time >= test)
    if len(ids) != 5627:
        raise ValueError("Unexpected assessment size")
    data = dict(name="CENC_30", t=((df.time-aux)/day).to_numpy(), time=df.time.to_numpy(),
                la=df.latitude.to_numpy(), lo=df.longitude.to_numpy(), m=df.magnitude.to_numpy(),
                aux=aux, mc=3., T_train=(start-aux)/day, T_test=(test-aux)/day,
                T_end=(end-aux)/day, T_val=(pd.Timestamp("1999-01-01")-aux)/day,
                cfg=cfg, par=par, poly_xy=xy, poly=Polygon(xy), area=float(par["area"]),
                beta=par["beta"], test_idx=ids)
    return order_ties(data), df.iloc[:ids[0]].copy()


def load(root: Path | None, src: Path):
    from forecast_v52.catalog import uniform_fit
    from shapely import intersects_xy

    root, src = (Path(root) if root is not None else None), Path(src)
    ref = (reference(root) if root is not None else
           pd.read_csv(Path(__file__).resolve().parents[1]/"results/v5.33/china_blocks.csv",
                       usecols=["start","end","events","regional","learner","second"]))
    # Original loader authenticates region.npy, joined.csv, cfg.json and
    # p30.json. It rounds joined marks to tenths and resolves tied origins.
    data, history = _joined(src)
    if (data["aux"] != pd.Timestamp("1971-01-01") or data["T_train"] != 5479
            or data["T_test"] != 15341 or data["T_end"] != 19358
            or len(history) != 17664 or history.time.max() >= pd.Timestamp("2013-01-01")):
        raise ValueError("Unexpected CENC split")
    large = pd.DataFrame({k:data[k] for k in ("t","la","lo","m")})
    if not intersects_xy(data["poly"],large.la.to_numpy(),large.lo.to_numpy()).all():
        raise ValueError("CENC target outside collection polygon")
    edges = np.r_[ref.start, ref.end.iloc[-1]]
    np.testing.assert_array_equal(np.diff(np.searchsorted(large.t.to_numpy(),edges)),ref.events)
    small = pd.read_csv(_checked(src/"preprocessed.csv", SMALL),
                        usecols=["time","latitude","longitude","magnitude"],parse_dates=["time"])
    small = small[(small.magnitude>=1.) & (small.magnitude<2.95)
                  & (small.time>=data["aux"]) & (small.time<"2024-01-01")].copy()
    small["t"] = (small.time-data["aux"])/pd.Timedelta(days=1)
    if (len(small)!=519556 or (small.t<15341).sum()!=199833
            or not small.time.is_monotonic_increasing):
        raise ValueError("Unexpected CENC small-parent selection")
    if not intersects_xy(data["poly"],small.latitude.to_numpy(),small.longitude.to_numpy()).all():
        raise ValueError("CENC parent outside collection polygon")
    small = small.rename(columns={"magnitude":"m","latitude":"la","longitude":"lo"})
    events = pd.concat([large.assign(large=True),small[list(large)].assign(large=False)],
                       ignore_index=True).sort_values(["t","m","la","lo"],kind="stable")
    if not np.isfinite(events[list(large)].to_numpy()).all():
        raise ValueError("Invalid CENC observation")
    # The original ledger did not save theta. Refit from pre-2013 history
    # only using the same inversion and configuration as the archived model.
    fit = uniform_fit(data,history)
    return events.reset_index(drop=True), ref, fit, data["poly_xy"], data["area"]
