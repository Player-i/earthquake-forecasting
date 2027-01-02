# V5.119 — December 2026 panel blocked before scoring

V5.66 identified three December 13–15, 2026 USGS sequences with positive issue-index lead. Their 28-day verification maturity is February 11, 2027, and the candidate intervals intersect the sealed V5.25 reservation. The required V5.25 alias/geometry inventory is unavailable. No forecast payload, catalog, label, weight, or target value was opened.

This version hardens V5.118 by requiring an explicit public-receipt timestamp and exact expected hashes for prior aliases, native geometry and reporting cells. Hash format alone no longer allows a candidate through. The output remains `necessary_metadata_candidates_only`; it never claims eligibility or produces a score. Synthetic tests: 4/4 pass.

The next empirical test remains a genuinely new, mature panel using V5.116's binary or disjoint M3/M4 endpoint. It requires authenticated original product bytes and receipts, complete prior reservation clearance, strictly causal equal information, independent calibration, exact native reporting cells and paired sequence uncertainty. No current API result can substitute for historical public-receipt provenance. Earlier ledgers and main remain unchanged.
