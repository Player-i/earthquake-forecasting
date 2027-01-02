# V5.120 — issuance-time catalog cutoff hardening

As of 2027-01-01, no new panel is scoreable. V5.43 remains sealed until
2027-01-10 04:00 UTC; V5.66's three December sequences mature on 2027-02-11
02:00 UTC and overlap the sealed V5.25 reservation (sealed until 2027-05-06).
No labels, forecast payloads, catalogs, rates or weights are accessed.

V5.119 had a leakage gap: `catalog_cutoff_ms` was checked only against the
target start. V5.120 requires `catalog_cutoff_ms <= index_ms`, so a catalog
snapshot cannot contain information released after issuance. It also requires
explicit receipt-evidence identity and a receipt-evidence hash. These fields
are necessary metadata only; the gate still reports
`public_receipt_authenticated: false` and cannot produce a score.

When a genuinely new panel becomes mature, first supply an immutable original
product/receipt snapshot and clear the V5.25 reservation. Then use V5.116's
native binary or disjoint M3/M4 endpoint with strictly causal equal-information
inputs, chronological calibration and assessment samples, an integrated proper
endpoint score, paired sequence uncertainty, and fixed ablations. Preserve all
earlier ledgers and do not substitute mutable current API responses for
historical receipt evidence.
