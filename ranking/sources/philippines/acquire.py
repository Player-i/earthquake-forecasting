"""Verify and convert the PHIVOLCS local earthquake bulletin mirror, 2015–2025 UTC."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
PIN = "4f3c682282d21bb340a9c6041451d860cc6a658d"
URL = f"https://raw.githubusercontent.com/ftbernales/phivolcs-bulletins/{PIN}/"
SOURCES = {
    "csv/combined.csv": "5433ed762f9cb5d596d5196dea3e37994348ddaf87db06ebdae3a331bc1e7189",
    "LICENSE": "327b10372d660307b3445d1dc82b4c6935ed355061c968dfc63736ef7ea2a4dc",
}
START, SPLIT, STOP = (
    pd.Timestamp(f"{year}-01-01", tz="UTC") for year in (2015, 2017, 2026)
)


def fetch(name):
    path = HERE / "raw" / Path(name).name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL + name, timeout=90) as response:
            data = response.read()
    if sha256(data).hexdigest() != SOURCES[name]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if not path.exists():
        path.write_bytes(data)
    return path


def main():
    fetch("LICENSE")
    df = pd.read_csv(fetch("csv/combined.csv"), encoding="cp1252", low_memory=False)
    df.rename(columns={"Unnamed: 0": "source_index", "depth_km": "depth"}, inplace=True)
    assert df.source_index.is_unique and df.source_index.notna().all()
    # The mirror already converted Philippine Standard Time to UTC.
    df["datetime"] = pd.to_datetime(df.datetime, utc=True, errors="raise")
    df = df.loc[df.datetime.between(START, STOP, inclusive="left")].copy()
    # One longitude has a trailing nonbreaking space.
    for name in ("lat", "lon", "depth", "mag"):
        df[name] = pd.to_numeric(df[name].astype("str").str.strip(), errors="raise").astype("float64")

    selected = df.loc[
        df.mag.ge(2.95)
        & df.depth.between(-5, 700)
        & df.lat.between(-90, 90)
        & df.lon.between(-180, 180)
    ].copy()
    before = len(selected)
    selected.drop_duplicates(subset=selected.columns.drop("source_index"), inplace=True)
    print(f"{len(df)} source rows in window, {before} valid qualifying rows, "
          f"{before - len(selected)} exact duplicates removed.")
    selected["id"] = "phivolcs:" + selected.source_index.astype("str")
    selected["t"] = selected.datetime.dt.as_unit("ms").astype("int64")
    selected.sort_values("t", kind="stable", inplace=True)

    columns = ["id", "t", "lat", "lon", "depth", "mag"]
    for name, part in (("train", selected.loc[selected.datetime < SPLIT]),
                       ("test", selected.loc[selected.datetime >= SPLIT])):
        out = part[columns].reset_index(drop=True)
        assert out.id.is_unique and out.t.is_monotonic_increasing
        assert not out.isna().any().any()
        assert (pd.to_datetime(out.t, unit="ms", utc=True) ==
                part.datetime.reset_index(drop=True)).all()
        path = HERE / f"{name}.parquet"
        out.to_parquet(path, index=False, engine="pyarrow")
        pd.testing.assert_frame_equal(pd.read_parquet(path), out)
        print(f"{name} {len(out)} rows, {part.datetime.min()} to {part.datetime.max()}")

    days = pd.date_range(START, STOP, freq="D", inclusive="left", name="utc_date")
    counts = pd.DataFrame({
        "source_rows": df.datetime.dt.floor("D").value_counts(),
        "retained_rows": selected.datetime.dt.floor("D").value_counts(),
    }).reindex(days).fillna(0).astype("int64")
    counts.to_csv(HERE / "inventory.csv", date_format="%Y-%m-%d")
    print(counts.groupby(days.year).sum().to_string())
    empty = counts.index[counts.source_rows == 0]
    print(f"{len(empty)} UTC dates without any raw report, last on {empty.max()}")


if __name__ == "__main__":
    main()
