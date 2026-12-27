# V5.68 · Later weeks with direct verification

Apply the complete V5.67 forecast, reference, score, uncertainty and
decision protocol unchanged. Freeze both panels before scoring either.
Use cohort.py with original starts from September 23, 2026 UTC, ends by
November 12 at 08 UTC, 2026 mainshocks and disjoint original cells.
All 48 issues must meet the 300 s lead. The two panels can share
mainshocks. No results are pooled.

Replace only the archive verification source. Query direct USGS ComCat
within the minimally padded circle (1.005 times radius plus 10 m) from
start through the millisecond before end. Require complete counts
and valid, mature responses. Pin V5.64 canonical response digests
in Git before scoring. Recount against exact geometry and aliases
with the V5.64 scalar check. Stop on drift or missing records.
As a secondary boundary check omit us7000rms9, us7000s2bn, us7000tgb6
and us7000tesi because previous query buffers or inclusive endpoints
could touch their cells. All 48 remain primary.
