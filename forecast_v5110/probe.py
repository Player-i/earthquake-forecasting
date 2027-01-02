"""Bounded count-only USGS OAF discovery probe; never retrieve event rows or forecasts.

API contract: https://earthquake.usgs.gov/fdsnws/event/1/wsdl
Count GeoJSON example schema: https://victormurcia.github.io/API-Usage/
The two aggregate windows index *current* event origin time and product
association, not historical forecast publication time or frozen outcomes.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from forecast_v596.acquire import external, need

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/count"
CAP = 8192
TIMEOUT = 12
WINDOWS = {
    "jan_oct": ("2024-01-01T00:00:00.000Z", "2024-10-31T23:59:59.999Z"),
    "october": ("2024-10-01T00:00:00.000Z", "2024-10-31T23:59:59.999Z"),
}
MODES = {"ordinary": None, "with_deleted": "true", "deleted_only": "only"}
HEADERS = {"User-Agent": "OAF archive aggregate discovery audit/1.0",
           "Accept": "application/json", "Accept-Encoding": "identity"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def urls():
    for window, (start, end) in WINDOWS.items():
        for mode, flag in MODES.items():
            p = {"format": "geojson", "producttype": "oaf",
                 "starttime": start, "endtime": end}
            if flag is not None:
                p["includedeleted"] = flag
            yield window, mode, BASE + "?" + urlencode(p)


def unique_object(pairs):
    d = {}
    for k, v in pairs:
        need(k not in d, "duplicate count JSON key")
        d[k] = v
    return d


def parse_count(payload):
    need(isinstance(payload, bytes) and len(payload) < CAP, "count response size cap")
    # Refuse every non-scalar/record-shaped payload *before* decoding or
    # interpreting JSON, even if it happens to include a count field.
    # Normal JSON whitespace and either key order are accepted.
    need(re.fullmatch(rb'\s*\{\s*"(?:count|maxAllowed)"\s*:\s*[0-9]+'
                      rb'\s*,\s*"(?:count|maxAllowed)"\s*:\s*[0-9]+\s*\}\s*',
                      payload) is not None, "unexpected non-count response shape")
    obj = json.loads(payload.decode("utf-8", errors="strict"),
                     object_pairs_hook=unique_object)
    need(isinstance(obj, dict) and set(obj) == {"count", "maxAllowed"},
         "unexpected non-count response schema")
    # bool is an int subclass and is not a valid count.
    count, limit = obj["count"], obj["maxAllowed"]
    need(type(count) is int and count >= 0 and type(limit) is int and limit > 0,
         "invalid aggregate count fields")
    # /count can report counts in excess of query limit; never infer a
    # truncated event inventory (no event query is made).
    return {"count": count, "max_allowed": limit, "over_query_limit": count > limit}


def one(opener, window, mode, url):
    result = {"window": window, "mode": mode, "method": "GET", "url": url,
              "status": "blocked", "http_status": None}
    stage = "transport"
    try:
        with opener.open(Request(url, method="GET", headers=HEADERS), timeout=TIMEOUT) as r:
            result["http_status"] = r.status
            need(r.status == 200 and r.geturl() == url, "unexpected status or redirect")
            stage = "response_headers"
            ctype = r.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            need(ctype in ("application/json", "application/geo+json"), "non-JSON response")
            ce = r.headers.get("Content-Encoding")
            need(ce is None or ce.strip().lower() == "identity", "encoded response prohibited")
            declared = r.headers.get("Content-Length")
            if declared is not None:
                need(re.fullmatch(r"[0-9]+", declared) is not None and 0 <= int(declared) < CAP,
                     "invalid or over-cap content length")
            stage = "bounded_count_parse"
            payload = r.read(CAP)
            # A response reaching the cap is rejected even if valid JSON;
            # we do not read an extra byte just to test stream exhaustion.
            need(len(payload) < CAP, "count response reached cap")
            need(declared is None or len(payload) == int(declared), "content length mismatch")
            parsed = parse_count(payload)
            result.update(parsed, status="ok", response_bytes=len(payload),
                          content_type=ctype)
    except HTTPError as exc:
        result.update(http_status=exc.code, error_type="HTTPError", failure_stage=stage)
        exc.close()  # never read an error response body
    except Exception as exc:
        # Never retain exception messages or bodies, which may contain rows,
        # URLs from unexpected servers, or opaque proxy internals.
        result.update(error_type=type(exc).__name__, failure_stage=stage)
    return result


def consistency(rows):
    table = {(r["window"], r["mode"]): r["count"]
             for r in rows if r["status"] == "ok"}
    comparisons = {}
    for name in WINDOWS:
        keys = [(name, m) for m in MODES]
        if all(k in table for k in keys):
            ordinary, combined, only = (table[k] for k in keys)
            comparisons[name] = {
                "ordinary_le_with_deleted": ordinary <= combined,
                "deleted_only_le_with_deleted": only <= combined,
                "additive_identity": ordinary + only == combined,
                "with_deleted_minus_ordinary": combined - ordinary,
                "with_deleted_minus_ordinary_minus_deleted_only": combined - ordinary - only,
            }
        else:
            comparisons[name] = None
    comparisons["october_le_jan_oct_by_mode"] = {
        mode: (table[("october", mode)] <= table[("jan_oct", mode)])
        if ("october", mode) in table and ("jan_oct", mode) in table else None
        for mode in MODES}
    return comparisons


def probe(opener=None):
    opener = opener or build_opener(NoRedirect())
    rows = [one(opener, window, mode, url) for window, mode, url in urls()]
    n = sum(r["status"] == "ok" for r in rows)
    unexpected = sum(r.get("failure_stage") == "bounded_count_parse" for r in rows)
    return {
        "status": "count_metadata_complete" if n == 6 else "blocked",
        "stage": "aggregate_oaf_discovery_counts_only",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requests_attempted": len(rows), "successful_counts": n,
        "forecast_values_read": False, "target_values_read": False,
        "event_rows_read": None if unexpected else False,
        "event_level_endpoint_requested": False, "event_records_used": False,
        "unexpected_body_responses": unexpected,
        "assessment_score": None,
        "historical_original_issuance_verified": False,
        "records": rows, "consistency": consistency(rows),
        "limitations": (
            "Counts reflect current ComCat event origins and OAF association; "
            "includedeleted=only selects deleted events, not withdrawn OAF products. "
            "A zero difference does not rule out withdrawn products or unavailable original forecasts. "
            "The three sequential requests are not an atomic catalog snapshot. "
            "No historical issue time, release contents, forecast count, input history, or eligible outcome has been verified."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    out = external(a.out)
    need(not out.exists(), "fresh output required")
    receipt = probe()
    with out.open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(receipt["status"], receipt["successful_counts"], "/", receipt["requests_attempted"])
    return 0 if receipt["status"] == "count_metadata_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
