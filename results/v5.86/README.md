# V5.86 — NZ release-receipt metadata audit: no assessment authorized

[Locked protocol](https://github.com/Player-i/earthquake-forecasting/commit/c46d018ef8f923bd200efefee292007da45dc7ad), [audit ledger](audit.json). The six fixed January–June 2026 Harte M38 ETAS windows and 30 original forecast/issue artifact identities are unchanged from V5.84.

## Result

- Internet Archive Wayback CDX exact-URL metadata queries: 2/6 folder queries returned valid empty indexes; 4 returned HTTP 503. As at least one was valid, all 60 prespecified item-URL queries were made: 48 valid empty indexes, 11 HTTP 429 and one HTTP 503. Thus **50 valid empty indexes, zero capture rows, 16 unavailable queries**. HTTP failures are not interpreted as no captures; no retries or alternative selection.
- All six Drive folder-listing requests returned HTTP 200, with all 30 expected item IDs present. No inspected row exposed an explicit named creation, modification, publication or revision clock attribute. This does not establish that undocumented embedded data lacks timestamps; they were deliberately not interpreted. Listings establish present existence, not receipt of the as-issued bytes.
- Zero independent capture leads, **zero of six assessment windows eligible**. No forecast item content, target, simulated events, issue-message body, or archive replay fetched. No assessment score; no conclusion about model skill. No raw HTML or other raw data committed, only public artifact metadata/digests and statuses.

The source's approximate online release follows its nominal target start, and original bytes/public availability and post-release simulation support remain unresolved. For the 16 failed queries, even metadata absence cannot be established. A credible next gate would require original, independently timestamped publication receipts and hashes covering the forecast artifacts (or exact immutable release metadata supplied by the publisher), plus provable post-release event-time scoring support and overlap clearance. Do not score these windows from a modified Drive listing or retrospectively generated data. No email sent or promised. V5.84 and protected research panels remain unchanged.

## Reproduce

From checkout root, `python -m forecast_v586.probe --out /tmp/v586_replay.json` with a new outside path. CDX metadata and current Drive HTML hashes may change; no archive payload access is permitted. Six synthetic tests passed, both before and after the lock (`python -m unittest forecast_v586.test_probe`), covering frozen sample pin, index field validation, exact URLs, capture clock/MIME/status screening, and row attribute scope. The live probe executed; 72 requests total including the six Drive listings. Only the metadata gate was tested; no likelihood comparison is applicable yet.
