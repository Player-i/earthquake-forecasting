"""Read the pinned GeoNet snapshot, fitted regional kernel and delayed score ledger.

Times are elapsed days since 2000-01-01 UTC. GeoNet supplied raw M>=4
before rounding marks to tenths. Keep the smaller marks at full precision.
"""
import gzip
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

PINS = {
    "challenge_transfer/geonet.csv": "83a4dbb50dd0701c0d65768dd8c15b26b3c35a1ba3f2cdc3554b26792a2b2bcb",
    "ten/nz/smaller.csv.gz": "2cecd9d6e30af94a3916901ca6a4e4a6e888c67ba9893ed1451458a86949b579",
    "results/challenge_transfer/manifest.json": "57d43d0de42313988fe42606aa30f59eaf074c740fbdb24937bba1145af1d186",
    "ten/nz/results/blocks.csv": "9a8c7b5ef449e7287ca27f2c3dee6ea279a94e4b4c2bfb5b9467f5186eaacb6d",
}
POLY = np.array([[-48.,164.],[-48.,180.],[-34.,180.],[-34.,164.]])


def _read(root, name):
    data = (root/name).read_bytes()
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    if sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Changed GeoNet input: {name}")
    return data


def _events(big, small):
    big = big.rename(columns={"Id":"id", "latitude":"la", "longitude":"lo", "magnitude":"m"})
    if not (big.m.ge(4.).all() and small.m.between(2.,4.,inclusive="left").all()
            and np.isfinite(small.depth).all()):
        raise ValueError("Invalid GeoNet magnitude split or depth")
    data = pd.concat([big.assign(large=True), small.assign(large=False)],ignore_index=True)
    times = pd.to_datetime(data.time,utc=True).dt.round("ms")
    data["t"] = (times-pd.Timestamp("2000-01-01",tz="UTC"))/pd.Timedelta(days=1)
    if not (data.id.notna().all() and data.id.is_unique and
            np.isfinite(data[["la","lo","m","t"]].to_numpy()).all()
            and data.la.between(-48,-34).all() and data.lo.between(164,180).all()
            and data.t.between(0,9497,inclusive="left").all()):
        raise ValueError("Invalid or duplicated GeoNet source")
    return data[["t","la","lo","m","large"]].sort_values("t",kind="stable").reset_index(drop=True)


def _reference(ledger):
    keys = ["start","end","events","regional"]
    primary, dense = [ledger.loc[ledger.stream==s,keys+["late_joint"]].reset_index(drop=True)
                      for s in ("primary","dense")]
    if not primary[keys].equals(dense[keys]) or len(primary)*2 != len(ledger):
        raise ValueError("Mismatched GeoNet score streams")
    ref = primary.rename(columns={"late_joint":"learner"})
    ref["second"] = dense.late_joint
    if not np.isfinite(ref.to_numpy()).all():
        raise ValueError("Missing GeoNet block")
    return ref


def load(root: Path):
    """Return events, block reference, regional fit, (latitude,longitude) polygon and km² area."""
    root = Path(root)
    def csv(name, **kw):
        return pd.read_csv(BytesIO(_read(root,name)),float_precision="round_trip",**kw)
    events = _events(csv("challenge_transfer/geonet.csv",dtype={"Id":str}),
                     csv("ten/nz/smaller.csv.gz",dtype={"id":str}))
    ref = _reference(csv("ten/nz/results/blocks.csv"))
    edges = np.r_[np.arange(5844.,9497.,30.),9497.]
    targets = events.loc[events.large,"t"]
    if len(events)!=284575 or not targets.is_unique:
        raise ValueError("GeoNet catalog coverage changed")
    np.testing.assert_array_equal(targets.searchsorted([1827.,5844.,9497.]),[1935,5192,7606])
    np.testing.assert_array_equal(ref.start,edges[:-1])
    np.testing.assert_array_equal(ref.end,edges[1:])
    np.testing.assert_array_equal(ref.events,np.diff(targets.searchsorted(edges)))
    meta = json.loads(_read(root,"results/challenge_transfer/manifest.json"))
    fit = {key:meta["regional"][key] for key in ("theta","m_ref")}
    return events,ref,fit,POLY.copy(),meta["area_km2"]
