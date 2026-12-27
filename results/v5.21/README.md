# V5.21 · Matching the ETAS count did not establish a weekly advantage

[Protocol](https://github.com/Player-i/earthquake-forecasting/commit/34c6930660e85ce194a5d2f89e4a0d05702d6403)
· [All comparisons](summary.csv)

Over 72 consecutive weeks (182 Southern California M≥3 reports),
using refitted adaptive online ETAS to set the forecast count recovered
2.669 nats relative to V5.10 but still lost 6.849 nats to ETAS.
The paired intervals admit a loss or a gain. The criterion failed.
No change to the model follows.

| Integrated likelihood per report | Gain | Paired 95% |
|---|---:|---:|
| Count matched / ETAS | 0.9631 | 0.8141–1.1541 |
| Integration samples reversed / ETAS | 0.9711 | 0.8202–1.1670 |
| Count matched / original V5.10 | 1.0148 | 0.9795–1.0399 |
| Original V5.10 / ETAS | 0.9490 | 0.7984–1.1533 |
| Fixed 0.95 / ETAS | 0.9679 | 0.8190–1.1583 |
| Unscaled / ETAS | 0.9705 | 0.8211–1.1579 |

Each forecast covers the entire week from Sunday 00 UTC. The first
issue was September 15, 2024 and the last January 25, 2026. Only the
history available at issue contributes. All gains use paired total
natural log scores including quiet weeks. ETAS is the same online
refitted adaptive comparator throughout. Other studies that refresh
after each report answer a different question.

## Why the held-out totals differ

The learned intensity was multiplied by ETAS expected reports divided
by its own integral on sample A. Both are available before outcomes.
On independent sample B the estimated total was 168.50 against ETAS
165.80 and original V5.10 146.67. Substituting 165.80 for the measured
penalty would overstate performance. The second calibration cancels to
numerical precision. Noisy normalization can reduce skill, so the
comparison cannot isolate timing and location error exactly.

## Robustness and verification

Four-week blocks gave 0.8269–1.1458. Removing each issue month in
turn gave 0.9358–0.9994. The older history cutoff gave 0.9695.
The registered February 16 omission gave 0.9583. That date applies
to the earlier daily experiment. For weekly forecasts, the truncated
February 21 file affected only the February 23 early arm. An additional
post hoc omission of that pair gave 0.9725 for the early cutoff.
Neither cutoff sensitivity changed the conclusion.

The three sources gave 0.8355 (V5.15), 1.0338 (V5.14) and 0.9171
(V5.20). Treat these as descriptive. The two separated winters in
V5.20 are concatenated only for that source diagnostic. The primary
72 weeks have no gaps. The 10,000 two-week paired draws retain short
sequences but may miss longer dependence.

All 149 earlier targets matched the week-end +28-day trees exactly on
IDs, UTC milliseconds and 0.001° cells. The other 33 used those deadlines
directly. This verifies unmarked targets, not every catalog field.
SCEDC Git times proxy availability. These periods have already been
examined. A second implementation reproduced all 14 full-panel point
comparisons using the same ledgers. This is internal replication only.

## Reproduce

Run from the project root with repository requirements. The first
three commands work offline. For the release check supply a complete
[SCEDC history](https://github.com/SCEDC/SCEDC-catalogs) as in
[V5.18](../v5.18/README.md). The pinned manifests and source provenance
follow [V5.14](../v5.14/README.md), [V5.15](../v5.15/README.md)
and [V5.20](../v5.20/README.md).

~~~bash
python forecast_v521/independent.py
python -m forecast_v521.report
python -m pytest -q forecast_v517 forecast_v518 forecast_v519 forecast_v520 forecast_v521
python -m forecast_v521.deadline /path/to/SCEDC-catalogs
~~~
