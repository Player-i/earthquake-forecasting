"""Rebuild the IGP Peru catalog for 2000–2016 and 2017–2025 in UTC.

Source: Catálogo Sísmico Instrumental del Perú 1960–2025. Two public
mirrors host identical CSV bytes. FECHA_CORTE is publication metadata, not
the event date. HORA_UTC is HHMMSS with leading zeros omitted.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = "https://raw.githubusercontent.com/"
URLS = [
    ROOT + "wsaucedov/catalogo-sismico-dashboard/388f723726b4cd26fea3bf70630d2a8eb81e92a1/data/Catalogo_Sismico.csv",
    ROOT + "vicdocumet04/peru-earthquakes-analysis/b242260e2b043691bb1217e341c2fc8e9f033abf/data/raw/IGP_catalogo_sismico_1960_%202025_Dataset.csv",
]
PIN = "72ce039181bb42ce04f2fd3369c17eeecf7f7fa01f65b8e8c8816be4217c0f86"
COLUMNS = ["id", "t", "lat", "lon", "depth", "mag"]
BOX = (-16.95, -3, -85, -68)
SPLITS = [("train", "2000", "2017"), ("test", "2017", "2026")]


def download():
    for url in URLS:
        try:
            with urlopen(url, timeout=90) as req:
                raw = req.read()
        except OSError:
            continue
        if sha256(raw).hexdigest() == PIN:
            return raw
    raise OSError("Could not download pinned IGP CSV")


def split(raw, name, start, stop):
    source = pd.read_csv(BytesIO(raw), sep=";", dtype=str)
    src = source.loc[(source.FECHA_UTC >= start) & (source.FECHA_UTC < stop)]
    stamps = src.FECHA_UTC + src.HORA_UTC.str.zfill(6)
    dt = pd.to_datetime(stamps, format="%Y%m%d%H%M%S", utc=True, errors="coerce")
    if dt.isna().any() or not dt.dt.strftime("%Y%m%d%H%M%S").eq(stamps).all():
        raise ValueError("Invalid event timestamp")
    frame = pd.DataFrame({
        "id": "igp-" + src.ID, "t": dt.dt.as_unit("ms").astype("int64"),
        "lat": src.LATITUD.astype(float), "lon": src.LONGITUD.astype(float),
        "depth": src.PROFUNDIDAD.astype(float), "mag": src.MAGNITUD.astype(float),
    })
    south, north, west, east = BOX
    keep = (frame.lat.between(south, north) & frame.lon.between(west, east) &
            frame.depth.between(-5, 700) & frame.mag.ge(2.95))
    frame = frame.loc[keep, COLUMNS]
    frame = frame.drop_duplicates(COLUMNS[1:]).sort_values(["t", "id"], ignore_index=True)
    if (not frame.id.is_unique or frame.isna().any().any() or
            not frame.mag.lt(10).all() or not frame.lat.between(-90, 90).all() or
            not frame.lon.between(-180, 180).all()):
        raise ValueError("Invalid event identifier or data")
    out = BASE / f"{name}.parquet"
    frame.to_parquet(out, compression="zstd", index=False)
    pd.testing.assert_frame_equal(frame, pd.read_parquet(out))
    print(name, sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    data = download()
    for release in SPLITS:
        split(data, *release)
