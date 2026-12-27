"""Rebuild Icelandic Meteorological Office SIL catalog splits from a pinned R mirror."""

from __future__ import annotations

import bz2
from hashlib import sha256
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIN = "bcee2a80dc739be8a6f4ea6c05b80def58c85173"
URL = (
    "https://raw.githubusercontent.com/bgautijonsson/jardskjalftar/"
    f"{PIN}/data/jardskjalftar.rda"
)
DIGEST = "925662aa1d568f0c5ba4867990bddddd20ce4b154b72628a414057734a659f10"
START, SPLIT, STOP = (
    int(pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp())
    for year in (2000, 2017, 2023)
)


def fetch() -> bytes:
    path = HERE / "raw" / "jardskjalftar.rda"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected Iceland archive digest")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return data


def read_archive(data: bytes) -> pd.DataFrame:
    """Read this exact R version-2 XDR sf table, without an R installation."""
    raw = bz2.decompress(data)
    # R serialization uses 32-bit tags and lengths and big-endian IEEE doubles.
    # This specific tibble stores time, depth, m, ml and a list of XY POINTs.
    def tag(kind: int, size: int) -> bytes:
        return struct.pack(">II", kind, size)

    root = b"jardskjalftar" + tag(0x313, 5) + struct.pack(">I", 0x30E)
    if not raw.startswith(b"RDX2\nX\n") or raw.count(root) != 1:
        raise ValueError("Unexpected R table")
    offset = raw.index(root) + len(root)
    n = struct.unpack_from(">I", raw, offset)[0]
    time_start = offset + 4
    time_end = time_start + 8 * n
    depth_start = raw.index(tag(14, n), time_end) + 8
    attributes = raw[time_end:depth_start]
    if b"GMT" not in attributes or b"POSIXct" not in attributes:
        raise ValueError("Expected GMT seconds since the Unix epoch")

    def vector(start: int) -> np.ndarray:
        return np.frombuffer(raw, dtype=">f8", count=n, offset=start).astype("float64")

    times = vector(time_start)
    depth = vector(depth_start)
    m_start = depth_start + 8 * n + 8
    ml_start = m_start + 8 * n + 8
    for start in (m_start, ml_start):
        if raw[start - 8:start] != tag(14, n):
            raise ValueError("Unexpected magnitude vector")
    # R's readr::parse_number sometimes serializes 2.95 as 2.9499999999999997.
    # Restore the published hundredths before applying the inclusive threshold.
    ml = vector(ml_start)
    np.testing.assert_allclose(ml, ml.round(2), rtol=0, atol=1e-12)
    ml = ml.round(2)
    geom = ml_start + 8 * n + 8
    point = tag(0x30E, 2)
    if raw[geom - 8:geom] != tag(0x313, n) or raw[geom:geom + 8] != point:
        raise ValueError("Unexpected geometry list")
    stride = raw.index(point, geom + 8) - geom
    if stride != 78 or b"POINT" not in raw[geom:geom + stride]:
        raise ValueError("Expected a regular list of WGS84 points")
    coords = np.ndarray(
        (n, 2), dtype=">f8", buffer=raw, offset=geom + 8, strides=(stride, 8)
    ).astype("float64")
    # The README's 1994-02-08 example anchors XY ordering, magnitude and time.
    np.testing.assert_allclose(
        [times[0], depth[0], ml[0], *coords[0]],
        [pd.Timestamp("1994-02-08T03:30:22Z").timestamp(), 4.082, 2.25, -19.41148, 66.40826],
        rtol=0, atol=1e-6,
    )
    return pd.DataFrame({
        "seconds": times, "lat": coords[:, 1], "lon": coords[:, 0],
        "depth": depth, "mag": ml,
    })


def main() -> None:
    df = read_archive(fetch())
    selected = df.loc[
        df.seconds.between(START, STOP, inclusive="left")
        & df.lat.between(-90, 90)
        & df.lon.between(-180, 180)
        & df.depth.between(-5, 700)
        & df.mag.ge(2.95)
        & np.isfinite(df.mag)
    ].drop_duplicates().copy()
    assert selected.seconds.mod(1).eq(0).all()
    selected["id"] = "imo-sil:" + (selected.index + 1).astype("str")
    selected["t"] = selected.seconds.astype("int64") * 1000
    selected.sort_values("t", kind="stable", inplace=True)
    cols = ["id", "t", "lat", "lon", "depth", "mag"]
    for name, mask in (("train", selected.seconds < SPLIT), ("test", selected.seconds >= SPLIT)):
        part = selected.loc[mask, cols].reset_index(drop=True)
        assert part.id.is_unique and part.t.is_monotonic_increasing
        path = HERE / f"{name}.parquet"
        part.to_parquet(path, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), part)
        if name == "train":
            print(f"Wrote {len(part)} development events")
    print("Both Iceland splits passed schema and round-trip checks.")


if __name__ == "__main__":
    main()
