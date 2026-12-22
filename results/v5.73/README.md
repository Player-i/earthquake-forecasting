# V5.73 · ISC preferred-origin challenge changes one matched monthly class

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/6bbaf39178f924d97112a1e63c76ce439fdc0576) · [Access](access.csv) · [Class recount](classes.csv) · [Prior recovery](recovery.csv) · [Paired scores](summary.csv)

**Independent verification gate still fails.** All 14 ISC responses
were obtained (11 empty HTTP 204, three QuakeML with five total returned
events). The 13 earlier response hashes were verified and reused
unchanged. Only one request was retried after cooldown. Independent
DOM/chord-distance recount confirmed all preferred/linked classes,
query geometries, instants and response hashes.

The V5.63 panel remained unchanged. V5.64's original ComCat label
digests recovered on eight of nine months, all previously below M3.
The ninth digest changed before acquisition, and its original label is
unavailable; this excludes the only original active month (from the
published original aggregate). The ISC preferred-origin class in one
otherwise hash-matched quiet month reached M4. The original nine-month
result is not re-scored. This is an upward-label sensitivity scenario,
not proof of a missing earthquake. Magnitude scales, origin/cell
assignment, shared source reporting and revision vintage may differ.
The other recovered subset's seven labels stayed quiet in the scenario.

| Original decision panel and comparison | Original ratio | Positive-union stress ratio (exact paired 95%) |
|---|---:|---:|
| V5.63, 5 months, V5.29 / issued USGS | 1.3838 | 1.3838 (1.0116–2.3865) |
| V5.64, 8 digest-matched months, V5.29 / issued USGS | 2.0625 | 1.5465 (0.7042–3.3289) |
| V5.64, same subset, V5.63 mixture / issued USGS | 2.0164 | 1.6322 (0.8412–3.2748) |
| V5.64, same subset, mixture / V5.29 (persistence ablation) | 0.9776 | 1.0554 (0.9759–1.2312) |

All ratios are geometric probability ratios per issued 30-day
maximum-class decision, with original probability hashes and normalized
floored three-bin log likelihood, not continuous point-process gains.
The V5.29 ratio is multiplied by 0.7498 on the subset (exact paired
95% 0.4216–1.0000). The 1.30 multiplier is not independently established;
the stress interval includes parity. No refitting, calibration, or
reselection occurred.

All seven returned magnitude links lacked magnitude creationInfo/agencyID,
so failed explicit same-agency attribution requirements. A separate metadata
review found that the M4-class report has IDC origin agency and IDC magnitude
author, with native mb magnitude; the positive M3-class reports used NEIC
origin agency/author and native M. Author-field equivalence was not
preregistered; do not substitute it for the required agencyID. Thus zero same-agency-linked qualifying
reports **cannot be interpreted as no disagreement**, and the empty
agency-types table is intentional. ISC reviewed only through
2025-01-01 per service status; the cell queries select preferred
origins and lack a detection completeness guarantee. No source
provides an independent seismic truth panel here.

## Reproduction and next test

Keep original issue pairs and response XML external. Use the earlier
[V5.63](../v5.63/README.md) and [V5.64](../v5.64/README.md) restore
instructions. Preserve the original V5.64 response fingerprints: one
is unrecoverable from the newly fetched target catalog. To repeat
the analysis using the exact locked responses, verify every cached
response against this final access ledger before invoking the
V5.72 scoring runner on a new output directory (it reuses response
metadata/XML without network requests). A fresh source retrieval is
a new vintage; it must not overwrite these hashes or masquerade as
a reproduction.

The next useful step is to resolve ISC provenance and magnitude scale
of the single positive class discrepancy using source metadata, not
alter the models on the examined cells. Then assess untouched V5.43
week targets after 2027-01-10 04 UTC and V5.66 month targets after
2027-02-11 02 UTC, with their protected release deadlines. For truly
independent verification seek documented magnitude-complete regional
observations before any score; keep V5.25 sealed until May 6.

Test status: full available V5.23–73 suite **353 passed, 2 skipped**
(external fixtures); 31 tests specific to V5.71–73 passed. All three
version protocols were committed before any new source scoring or
retrieval for that iteration. No raw source payloads, training weights
or caches are committed.

Independent offline verifier (no network):

~~~bash
python -m forecast_v573.verify "$data" "$work63" "$work64" "$isc_cache" results/v5.73
~~~

Verified all 14 exact queries, response digests and class calculations;
the earlier 13 successful responses remained unchanged. All 54 score
and exact interval rows reproduced using independent normalized
three-class log probability and multinomial enumeration.
