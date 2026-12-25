"""Rebuild the GeoNet extract from a pinned raw CSV, using the standard library."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

URL = ("https://quakesearch.geonet.org.nz/csv?bbox=164,-48,180,-34&minmag=4"
       "&startdate=2000-01-01&enddate=2026-01-01")
RAW = "91dc86ca05931c6e9c6c7e54ec3ecbd65ca9e71744894965343d7472e229766e"
SHA = "83a4dbb50dd0701c0d65768dd8c15b26b3c35a1ba3f2cdc3554b26792a2b2bcb"
CATALOG = Path(__file__).with_name("geonet.csv")


def filtered(data):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["Id", "time", "latitude", "longitude", "magnitude"])
    selected = []
    for row in csv.DictReader(StringIO(data.decode("utf-8"))):
        if row["eventtype"] != "earthquake":
            continue
        t = row["origintime"]
        lat, lon = row["latitude"], row["longitude"]
        mag = Decimal(row["magnitude"])
        if ("2000-01-01" <= t < "2026-01-01" and -48 <= Decimal(lat) <= -34
                and 164 <= Decimal(lon) <= 180 and mag >= 4):
            selected.append([row["publicid"], t, float(lat), float(lon),
                             mag.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)])
    writer.writerows(sorted(selected, key=lambda row: row[1]))
    return out.getvalue().encode("utf-8")


def checked(path=CATALOG):
    data = path.read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("Different GeoNet inputs")
    return data


def audit(data):
    digest = sha256(data).hexdigest()
    if filtered(data) != checked():
        raise ValueError("GeoNet catalog has changed. Use the committed extract. Raw hash " + digest)
    print("Identical five-column extract.", "Original raw snapshot." if digest == RAW
          else "Other content has changed. Raw hash " + digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Local CSV, defaults to a fresh GeoNet download")
    args = parser.parse_args()
    if args.raw:
        audit(args.raw.read_bytes())
    else:
        with urlopen(URL, timeout=90) as source:
            audit(source.read())
