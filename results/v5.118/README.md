# V5.118 — USGS native-endpoint audit, blocked before scoring

V5.118 adds a metadata-only gate for future authentic USGS OAF comparisons. It requires exact product identity, update/index/public-receipt clocks, separate content hashes, native reporting-cell and target semantics, alias/geometry reservations and strict causal lead. Payloads and target values are explicitly rejected.

Synthetic unit tests: 4/4 passed. No forecast, catalog, label, weight or assessment bytes were read. No new model result was produced. The current blocker remains authenticated historical release receipts and complete non-overlap reservations. The next empirical test will use V5.116's native binary or disjoint M3/M4 endpoint, not an invented Poisson full-count likelihood.
