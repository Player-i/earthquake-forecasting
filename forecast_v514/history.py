"""Build the SCEDC training history using only files released by January 2025."""
import json
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256

import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from etas.inversion import polygon_surface

from challenge_issue import run as base

SOURCE = "https://raw.githubusercontent.com/ss15859/EarthquakeNPP/f2f69e17cbc979ddde2e6c0f06c1349ca2e401e9/"
FILES = {
    "Datasets/SCEDC/SCEDC_catalog.csv": "744b49cd91e401f66c081b4d930336af589e5e5f1e140a01d45ec96d98c3d0c9",
    "Datasets/SCEDC/SCEDC_shape.npy": "cef0c4dc75c897f6c3f134dab2c22e0928614b94f9ec157feaddbc357e29ffc2",
    "Experiments/ETAS/config/SCEDC_30.json": "80f24a551bd1ce78fdff7441f8492b71fa09ab2ce1c413e2d67aa37167b15dde",
}
START = pd.Timestamp("2025-01-01", tz="UTC")
CUTOFF = pd.Timestamp("2025-01-31T00:00:01Z")


def vintage(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for rel, digest in FILES.items():
        path = folder/Path(rel).name
        if not path.exists():
            with urlopen(SOURCE+rel, timeout=120) as stream:
                raw = stream.read()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Unexpected vintage input")
            path.write_bytes(raw)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed vintage input")
    cfg = json.loads((folder/"SCEDC_30.json").read_text())
    xy = np.load(folder/"SCEDC_shape.npy", allow_pickle=False)
    poly = Polygon(xy)
    if not poly.equals(Polygon([(32,-122), (37,-122), (37,-114), (32,-114)])):
        raise ValueError("Region mismatch")
    frame = pd.read_csv(folder/"SCEDC_catalog.csv")
    frame["origin"] = pd.to_datetime(frame.time, format="mixed", utc=True)
    frame = frame.rename(columns={"latitude":"lat", "longitude":"lon", "magnitude":"mag", "index":"eid"})
    aux = pd.Timestamp(cfg["auxiliary_start"])
    end = pd.Timestamp(cfg["testwindow_end"])
    seen = base.eligible(frame, aux.tz_localize("UTC"), end.tz_localize("UTC"), 3.)
    if len(seen) != 14491:
        raise ValueError("Unexpected historical sample")
    points = arrays(seen, aux)
    return dict(name="SCEDC_30", cfg=cfg, poly=poly, poly_xy=xy, area=float(polygon_surface(poly)),
                aux=aux, mc=3., T_train=(pd.Timestamp(cfg["timewindow_start"])-aux)/base.DAY,
                T_test=(pd.Timestamp(cfg["timewindow_end"])-aux)/base.DAY,
                T_end=(end-aux)/base.DAY, **points)


def arrays(seen, aux):
    t = seen.origin.dt.tz_convert(None)
    return base.order_ties(dict(time=t.to_numpy(), t=((t-aux)/base.DAY).to_numpy(),
                                la=seen.lat.to_numpy(), lo=seen.lon.to_numpy(), m=seen.m.to_numpy()))


def append(data, seen):
    extra = arrays(seen, data["aux"])
    if (extra["t"] < data["T_end"]).any():
        raise ValueError("History overlap")
    return dict(data, **{k:np.concatenate([data[k], extra[k]]) for k in extra})


def historical(old, folder, start=START, cutoff=CUTOFF):
    archive = base.archive
    rows = archive._manifest("releases.csv")
    archive._check(archive._manifest("background.csv"), rows)
    annual = {int(r["issue"][:4]):r for r in rows}
    frames = []
    for year in range(2020, start.year):
        r = annual[year]
        if pd.Timestamp(r["revision_utc"]) > cutoff:
            raise ValueError("Annual release unavailable")
        frames.append(archive._catalog(folder, year, r["revision"], r["revision_sha256"]))
    frame = pd.concat(frames, ignore_index=True)
    if not frame.eid.is_unique:
        raise ValueError("Annual IDs overlap")
    added = base.eligible(frame, pd.Timestamp("2020-01-01", tz="UTC"), start, 3.)
    data = append(old, added)
    data.update(T_test=old["T_end"], T_end=(start.tz_localize(None)-old["aux"])/base.DAY,
                test_idx=np.arange(len(old["t"]), len(data["t"])))
    return data, set(frame.eid)


def train(folder):
    old = vintage(folder)
    regional, local, original = base.refit(old, old["T_test"])
    print("Fitted vintage bases", original["max_origin"], flush=True)
    trees = base.model.train(old, regional)
    return update(folder, old, regional, local, original, trees)


def update(folder, old, regional, local, original, trees, start=START, cutoff=CUTOFF):
    prior, ids = historical(old, folder, start, cutoff)
    fresh, adaptive, updated = base.refit(prior, prior["T_end"])
    fits = regional, local, fresh, adaptive
    state = base.historical(prior, fits, trees)
    info = {k:{f:d[f] for f in ("fit_end_exclusive", "max_origin", "csv_sha256", "fit_reports")}
            for k,d in [("original",original), ("updated",updated)]}
    return prior, ids, fits, trees, state, info
