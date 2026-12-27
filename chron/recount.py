"""Check the California score from bundled raw USGS files and frozen metadata.

Use chron.archive with the original V5.23 tables for independent confirmation
of the mainshock alias set and the issued comparator in the older archive.
"""
from hashlib import sha256
import json

import pandas as pd

from . import archive, refresh
from results.m4.check_autumn import require


def recount():
    root = archive.ROOT
    record = json.loads((root / "archive.json").read_bytes())
    refresh.bind()
    pair, forecasts = refresh.frozen()
    r = pair[1]
    product, content, meta, catalog = archive.sources(root / "source", r)
    ref = archive.reference(product, r)
    retrieved = archive.millis(catalog["retrieved_utc"])
    area = archive.coverage(meta, r, retrieved)
    require(record["query"] == area and record["vid"] == r.vid and
            record["aliases"] == sorted(archive.ALIASES) and
            record["catalog_sha256"] == catalog["sha256"] and
            record["forecast_sha256"] == r.forecast_sha256 and
            record["forecasts_sha256"] == refresh.FORECAST_SHA256 and
            record["retrieved_utc"] == catalog["retrieved_utc"] and
            record["catalog_rows"] == meta["expected_rows"], "Different verification record")
    y = archive.outcome(content, meta["expected_rows"], r, archive.ALIASES, area, retrieved)
    scores = pd.DataFrame([archive.aggregate(name, p[1, 1], ref, y)
                           for name, p in zip(refresh.MODELS, forecasts, strict=True)])
    raw = scores.to_csv(index=False).encode()
    require(raw == (root / "archive.csv").read_bytes() and
            sha256(raw).hexdigest() == record["scores_sha256"], "Different scores")
    return scores


if __name__ == "__main__":
    print(recount()[["model", "hits4", "expected4", "usgs_expected4", "gain"]].to_string(index=False))
