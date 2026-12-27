"""Build the later Mexico SSN extract. Run from its own directory, outside earlier studies."""
import hashlib
import io
from pathlib import Path
import urllib.request

import pandas as pd

BASE = Path(__file__).resolve().parent
REV = "7eaf5850f295f97f55b564915eef54aa9d32c857"
SOURCE = "manonpiano/sismos-analizador-profesional"
ASSET = "SSNMX_catalogo_19000101_20260628_m10_99.csv"
URL = f"https://raw.githubusercontent.com/{SOURCE}/{REV}/data/{ASSET}"
PIN = "6937881cab2df6d81fbf097b65daa6e98d2706441c246a28f72efefce7dbc8e6"
FIRST, STOP = "2025-09-01", "2026-06-01"
FIELDS = ["id", "t", "lat", "lon", "depth", "mag"]
RAW = BASE / ASSET
OUTPUT = BASE / "test.parquet"

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def get():
    if RAW.is_file():
        raw = RAW.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as stream:
            raw = stream.read()
    check(hashlib.sha256(raw).hexdigest() == PIN, "Unexpected source digest")
    if not RAW.is_file():
        RAW.write_bytes(raw)
    return raw

def normalized(raw):
    stream = io.BytesIO(raw)
    headers = [stream.readline().decode("utf-8").strip().strip('"') for _ in range(4)]
    check("DOI: 10.21766/SSNMX/EC/MX" in headers[0] and "2026-06-28" in headers[1],
          "Source or vintage mismatch")
    check(headers[2] == "Sismicidad del 1900-01-01 al 2026-06-28, mag. 1.0 a 9.9, todas las profundidades, en todo el pais.",
          "Unexpected query parameters")
    n = int(headers[3].split()[1])
    # After the n catalog rows, the SSN export includes a non-data citation footer.
    table = pd.read_csv(stream, nrows=n, low_memory=False, encoding="utf-8")
    check(len(table) == n and table["Fecha UTC"].notna().all(), "Data length mismatch")
    check(table["Fecha UTC"].max() == "2026-06-28", "End of catalog mismatch")
    x = table[(table["Fecha UTC"] >= FIRST) & (table["Fecha UTC"] < STOP)].copy()
    x["id"] = "ssn20260628:" + (x.index + 6).astype(str)
    dt = pd.to_datetime(x["Fecha UTC"] + " " + x["Hora UTC"], format="%Y-%m-%d %H:%M:%S", utc=True)
    x["t"] = dt.astype("datetime64[ms, UTC]").astype("int64")
    x["mag"] = pd.to_numeric(x["Magnitud"], errors="coerce")
    for src, dest in [("Latitud","lat"), ("Longitud","lon"), ("Profundidad","depth")]:
        x[dest] = pd.to_numeric(x[src], errors="raise")
    explosions = x["Referencia de localizacion"].str.contains("EXPLOS|BARRENO|CANTERA", case=False, na=False)
    keep = x.Estatus.isin(["revisado", "verificado"]) & x.depth.between(-5,700) & x.mag.ge(2.95) & ~explosions
    frame = x.loc[keep,FIELDS].sort_values(["t","id"], ignore_index=True)
    check(frame.id.is_unique and frame.notna().all().all(), "ID or missing fields")
    check(frame.lat.between(-90,90).all() and frame.lon.between(-180,180).all()
          and frame.mag.lt(10).all(), "Invalid coordinates or magnitude")
    dates = pd.to_datetime(frame.t, unit="ms", utc=True)
    check(dates.ge(FIRST).all() and dates.lt(STOP).all(), "Date outside new split")
    months = pd.date_range(FIRST, STOP, freq="MS", inclusive="left").strftime("%Y-%m").tolist()
    check(sorted(dates.dt.strftime("%Y-%m").unique()) == months, "Missing calendar month")
    return frame

def main():
    frame = normalized(get())
    buf = io.BytesIO()
    frame.to_parquet(buf, engine="pyarrow", index=False)
    payload = buf.getvalue()
    pd.testing.assert_frame_equal(frame, pd.read_parquet(io.BytesIO(payload)), check_exact=True)
    if OUTPUT.exists():
        check(OUTPUT.read_bytes() == payload, "Refusing to overwrite different extract")
    else:
        OUTPUT.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest(), OUTPUT.name)

if __name__ == "__main__":
    main()
