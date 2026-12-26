"""Validate V5.72 response cache and complete only missing 429 request."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

from forecast_v572.run import main

ROOT=Path(__file__).resolve().parents[1]
PIN="9c178140c2bb5beb8dc0381a74b75206e4ba4d8bbbea2698a432fb58a14772d7"

def validate(path,cache,now=None):
    if sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError("V5.72 access ledger changed")
    d=pd.read_csv(path)
    good=d[d.status=="ok"]
    bad=d[d.status!="ok"]
    if (len(d)!=14 or len(good)!=13 or len(bad)!=1 or
        bad.iloc[0].http_status!=429 or
        not bad.iloc[0].vid.startswith("us7000thsx/")):
        raise ValueError("unexpected prior acquisition status")
    for row in good.itertuples():
        raw=cache/(row.vid.split("/")[-1]+".xml")
        meta=json.loads(raw.with_suffix(".json").read_text())
        if (sha256(raw.read_bytes()).hexdigest()!=row.response_sha256 or
            any(meta[key]!=getattr(row,key) for key in
                ("url","http_status","response_sha256","retrieved_utc","n_bytes"))):
            raise ValueError("successful response cache mismatch")
    raw=cache/(bad.iloc[0].vid.split("/")[-1]+".xml")
    if raw.exists() or raw.with_suffix(".json").exists():
        raise ValueError("retry already attempted or unexpected cache state")
    latest=max(datetime.fromisoformat(x) for x in good.retrieved_utc)
    now=now or datetime.now(timezone.utc)
    if (now-latest).total_seconds()<90:
        raise ValueError("wait for access cooldown")
    return bad.iloc[0].vid

if __name__=="__main__":
    if len(sys.argv)!=6:
        raise SystemExit("Usage: python -m forecast_v573.run DATA WORK63 WORK64 CACHE OUTPUT")
    validate(ROOT/"results/v5.72/access.csv",Path(sys.argv[4]))
    main()
