# V5.65 · Direct discovery of additional short-history USGS issues

**No eligible new sequence within this search.** The 603 original
monthly windows meeting the short-history structural filter across 22
previously unreserved mainshocks were indexed between 33.841 and
2,356.333 seconds *after* the original window began. None qualified
even at zero lead. Keeping the 300-second deadline leaves no matched
skill estimate. No verification events or probability columns were
requested. No change to earlier tests or embargoes.

## Metadata-only availability check

The direct USGS OAF origin queries returned 102 mainshocks from
December 2024 through November 2025 and 98 from January 1 through
October 23, 2026. Exclude aliases of earlier reservations through
V5.64, including linked archive identities, and conservatively remove
origins within the protected Southern California 600 km circle in
both periods. This removed 162 prior IDs and 7 protected origins.

For the remaining 31, ComCat superseded-product metadata supplied
1,269 US UPDATE records on 24 sequences with separate forecast and
technical file hashes, valid clock ordering, and enough calendar time
for a 300-second lead plus 30 days by December 1, 2025 or November 22,
2026 UTC. The latter cap permits 28 days for verification. Match each
record by source, event, code and update time. All matched original
monthly M3/M4 window metadata in the pinned V5.23 archive.

Require positive catalog exposure below 60 days, original unfilled
circular Reasenberg–Jones issue, ordered cutoff and creation clocks,
and original 30-day bounds in the permitted periods. Apply the index
deadline before any further overlap or payload checks. A positive lead
would require a separate protocol and full validation before scoring.
A moved or shortened window cannot substitute for the published issue.

This audit covers current OAF discovery plus superseded products on
those events. Deleted-only events, origins outside the fixed searches
and other providers remain outside scope. The audit measures data
availability only.

## Replay

Use Python 3.12, NumPy, pandas, curl and the pinned V5.23 archive
directory as `data`. Preserve the external cache for exact replay.
Fresh responses may differ, including generation clocks.

```bash
work=$(mktemp -d)
python -m forecast_v565.screen "$data" "$work" --retrieve > "$work/first.json"
python -m forecast_v565.screen "$data" "$work" > "$work/second.json"
cmp "$work/first.json" "$work/second.json"
OAF_ARCHIVE="$data" OAF_DIRECT_METADATA="$work" python -m pytest -q --import-mode=importlib forecast_v565
```

See [audit.json](audit.json) for discovery and metadata hashes and
counts. No raw product or catalog files are committed.
