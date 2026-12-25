# V5.77 · IDC attribution reproduced across two ISC formats

[Locked repair](https://github.com/Player-i/earthquake-forecasting/commit/db405e31fe3a64a2c71aa02c34c428d52559578b) · [Aggregate ledger](audit.json)

**The source-semantic gate passed.** The original V5.74 ISF2 bytes
were authenticated, and only the exact diagnosed service wrapper was
removed. One event and one qualifying origin-linked IDC mb report
passed the original conservative time, depth, circle and rounded
magnitude predicates. The conditional fresh XML query returned one
event and one matching preferred-origin/magnitude pair, verified by
event and origin IDs plus fixed-column precision checks. The fresh
XML digest differs from the V5.73 lock; only the paired fresh vintage
is established, not recovery of its exact earlier bytes. The single
ISF retrieval was reused without refetching.

This confirms reported IDC attribution in two encodings of **the same
ISC source**, not independent event detection or a physical omission.
Native body-wave mb and USGS preferred magnitude/class need not be
equivalent; network coverage, location and catalog revisions remain
unresolved. Neither the frozen agencyID test nor any skill result is
changed. The earlier V5.73 matched-subset sensitivity remains V5.29
1.5465× (paired 95% 0.7042–3.3289) and V5.63 mixture 1.6322×
(0.8412–3.2748) relative to issued USGS. No new candidate was fit or
scored on these examined cells.

Six adapter tests and eight original parser tests passed. The
aggregate result reproduces offline using the original external
cache; no raw data committed:

~~~bash
python -m forecast_v577.adapter /path/to/isc74 /tmp/v577-replay.json
cmp /tmp/v577-replay.json results/v5.77/audit.json
python -m pytest -q forecast_v574 forecast_v577
~~~

Next: genuinely untouched and mature V5.43 weekly sequence targets
remain sealed until January 10, 2027, 04:00 UTC. Seek separately
archived actual prospective forecast rates with equivalent reporting
cells and an independently defined verification catalog; do not
retune this examined monthly panel.

The full available V5.23–V5.77 regression suite passed 368 tests,
5 skipped (unavailable external fixtures), plus 15 subtests.
Independent DOM/ISF/Decimal verifier rechecked source hashes,
origin/magnitude attribution and exact membership without networking:

~~~bash
python -m forecast_v577.verify /path/to/isc74 results/v5.77/audit.json
~~~
