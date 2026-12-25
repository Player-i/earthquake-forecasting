# V5.82 — Narrow correction of V5.78 source URL transcription

V5.78 is preserved as a blocked experiment. Its frozen source-only
access inventory contains 14 successfully retrieved and digest-verified
raw sources, nine successful nonrecursive Git API metadata objects,
and two exporter URL failures (HTTP 404). The earlier V5.76 access
ledger already identifies the correct exporter path. The V5.82 repair
changes exactly these two URLs, from `floatcsep/postprocess/web_export.py`
to `floatcsep/postprocess/web/export.py`, at the same pinned v0.6.1 and
v0.6.2 commits, preserving both SHA-256 pins and all V5.78 analytical
semantics. The complete approved new request list is `REPAIRS` in
`repair_source.py`; all other V5.78 inputs must be read from the
existing external cache and match the frozen V5.78 access ledger's
digests and sizes. Do not retrieve targets, HDF5, derived headers,
catalogs, forecasts, scores, or any new Git metadata.

Commit this protocol and tests before sending the two corrected
source requests. The inherited V5.78 access inventory must match
exactly the 25 stated entries with the two documented 404s and
23 successful objects; missing, altered or ambiguous inputs block
the checkpoint. Copy only verified inherited bytes to a separate
external cache; do not alter the earlier cache. Then collect exactly
the two corrected pinned exporter sources. Replay the full frozen
V5.78 source-chain analysis offline with only these corrected URLs,
not altered arithmetic or tests. Preserve prior report digest,
repair access metadata, replay audit/result, and any blocker. If
either source URL/hash fails, retain the failure with no alternative
endpoint or tag substitution.

Run after the lock:

```
python -m forecast_v582.repair_source results/v5.78/source_audit.json /tmp/v578_source_cache /tmp/v582_source_cache results/v5.82/source_audit.json --collect
python -m forecast_v582.repair_source results/v5.78/source_audit.json /tmp/v578_source_cache /tmp/v582_source_cache /tmp/v582_replayed.json
PYTHONPATH=$PWD:/tmp/v578/pkg PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --import-mode=importlib forecast_v578 forecast_v582
```

The offline replay is expected to reproduce identical scientific results
with acquisition-vs-cache status differences. The grade is **conditional
source-chain evidence only**: even a pass does not determine what the
actual historical dashboard runtime used, confirm original count
integrals, or authorize scoring. The actual artifact transformation and
assessment score remain false/null. Do not commit any source bytes,
forecast/catalog bytes or external caches.
