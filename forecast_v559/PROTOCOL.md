# V5.59 — Exhaustion checkpoint: mature original monthly forecasts

## Objective and freeze

Screen for additional, previously unexamined, non-overlapping 30-day
USGS Reasenberg–Jones original operational forecast windows in the
October 2026 assessment period, before any target query or scoring.
This is an eligibility-only checkpoint, not a new model fit or a forecast.

Reuse the V5.58 outcome-blind metadata protocol, with the explicit
additional opportunity to consider original 30-day windows starting
on or after 2026-10-03 UTC and ending strictly before 2026-11-20 UTC.
This cap leaves 28 days of maturation by 2026-12-18. Require all original
forecast release criteria: original USGS forecast, exact original
30-day cells with M3 and M4 bins, named Reasenberg–Jones model and
original circle, at least 60 days of issue-time history, update at
least five minutes before forecast start, consistent times and
integer elapsed-day age. Authenticate issue clocks and payloads before
any succeeding scoring, if eligible windows exist.

Exclude all earlier reservations (even failed and unscored); preserve
all V5.43 reserved aliases and windows, the protected Southern
California cap, the December 2025 protection and prior archive
temporal boundaries. Reserve the full V5.58 pinned screen (43 original
monthly windows, not only its eligible scored subset), SHA256
`0b3b6c504102d07751c50d372d440bdaf43df02231d6a2f40b206931161bec0f`.
Read only manifest/screen geometry, timestamps and aliases, and archived
version/cell metadata columns, never target counts, probabilities or
verification outcomes. For V5.43 earlier overlapping reservations,
use only locally cached original issue-time geometry whose file hash
matches the existing manifest; otherwise conservatively exclude the
entire temporal overlap regardless of geometry. No new sealed target
queries. Use the same circle distance convention and deterministic
chronological selection as V5.58; no overlapping cell or reused
mainshock among the additional assessment candidates.

A zero-candidate result means no new eligible assessment can be scored
from this specific pinned archive and date cap. Do not alter selection
or parameters after inspecting previous results to force a claimed
improvement. A successor must use genuinely new, matured forecast
windows, separate calibration/assessment, unchanged matched operational
reference and the full prior causal, authenticated, integrated likelihood
and paired uncertainty protocol. Preserve all sealed periods and prior
results. No live deployment, warnings, or new time schedule.

## Reproduction

From the repository root, with the immutable archive and previously
existing original-product caches outside the repository, run:

```bash
python -m forecast_v559.cohort \
  "$ARCHIVE_DATA_DIR" "$AUTUMN_WORK_DIR/raw" "$NEW_OUTPUT_CSV"
cmp "$NEW_OUTPUT_CSV" results/v5.59/screen.csv
```

The new output file must not already exist. The autumn work directory
also contains the original `meta/` aliases for V5.43. The underlying
archive inputs and prior manifests are validated against pinned hashes.
