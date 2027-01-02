# V5.102 — complete matched NZ static transfer; small gain, fails advancement

**Completed the previously blocked independent static-shape comparison, NOT an operational issuance comparison or the full learned ensemble.** The candidate (equal mixture) was unchanged since V5.96. Its two matched comparison arms are the separately normalized published New Zealand PPE and SUP spatial–magnitude maps with identical preassessment calendar-count intensity, cells and 123 daily exposures.

| Matched GeoNet preferred-report assessment July–Oct 2026 | PPE | SUP | Fixed 50:50 mixture |
|---|---:|---:|---:|
| Integrated joint log likelihood (nats) | −79.46614660 | −79.23143128 | −79.17449798 |
| Count likelihood (nats) | −21.71575704 | −21.71575704 | −21.71575704 |
| Expected count (all 123 days) | 5.30390144 | 5.30390144 | 5.30390144 |
| Observed reports | 5 | 5 | 5 |

| Mixture versus | Joint Δ (nats) | Per-report gain exp(Δ/5) | Paired 95% | Per-day gain |
|---|---:|---:|---:|---:|
| PPE | +0.29164862 | **1.06006447×** | 0.81935935–1.62776014× | 1.00237394× |
| SUP (stronger comparator) | +0.05693329 | **1.01145173×** | 0.72623613–1.28281722× | 1.00046298× |

Neither paired lower endpoint exceeds one; neither point reaches 1.30×. All advancement/stretch gates fail. Spatial gains +0.291731/+0.056897 nats; conditional magnitude is essentially zero (−0.00008210/+0.00003674); common count and quiet-day gains exactly zero. Four active days; 119 quiet days. Leave-one-week-out ranges 0.93685–1.25865× and 0.86324–1.10815×. 18 paired seven-day blocks with final short block, 10,000 draws, 132 zero-report draws excluded from each descriptive per-event interval. Five reports and the intervals give no convincing superiority. No retuning allowed on this examined panel.

## Integrity and independence
- V5.100 blocked on missing types and V5.101 blocked at target membership; both preserved. V5.101 pretarget calibration 126 reports (2014–21, 2,922 days); all 79,610 unknown/missing-type calendar-year records were out of physical support, so the conservative proposed hypothetical count sensitivity adds zero. This is not a physical completeness estimate. 
- V5.102 fixed only a documented WFS encoding. January 2024 independent control (same M≥4.9 query) returned zero rows with quoted eventtype, one unquoted, and 42 unfiltered (one earthquake, 41 outside network interest). The old frozen July–Oct receipt had zero WFS and five selected FDSN reports. Only one preregistered alternate WFS request was made, with date-only/unquoted type syntax. Same original QuakeML bytes and frozen source/forecast bytes reused. The corrected source had exact selected ID/day/native-bin concordance for all five reports across two encodings; numerical representations of coordinates/magnitude/time differed in encodings, but bins agreed. Independent Decimal re-implementation reproduced full integrated scores, decomposition, paired uncertainty, decisions and common-count sensitivity. Not external independent data or third-party replication.
- Frozen protocol `10ef65a2834808c61cc00761ae012508724b9675`, diagnostic implementation `62d58a2f670ab216ab8160d2cdb3670667be1cfd`, transport/synthetic tests `eb648a8b1973d9b3b6d63d5b8ca96fc7651d8c2a` and receipt-field alignment `9ea8d458f5610e5e79039b27fe7fc4634066059f`; old membership aggregate `2be224d3c53bb245512d449348a930409f50912b`; target receipt `a68e0585d3601895e02b7cd9454fc38f3e8e4f53` committed before parsing corrected WFS. V5.101 forecast receipt was committed before any target requests. All 50 focused V5.96–102 unittest cases passed, including 26 V5.100–102 tests.

## Limits and next experiment
The publication of static model shapes predates the assessment; this is not an original historical issuance archive. Preferred-report magnitudes/hypocentres are not the authors' original Mw/centroid outcome convention. Overlap with unrelated global-panel time windows is not ruled out. No full model, direct government warning comparison, worldwide SOTA or 1.30× finding. The prior CSEP V5.91 result was 1.02331× **for the fixed 0.95 count-scaled candidate relative to the original ETAS_DROneDayMd2.95 member**, not relative to a 0.95-scaled baseline (clarifies shorthand in V5.100 note). It failed its gate too. Next prioritize a genuinely distinct operator release archive with immutable issue-time receipts, matched reporting and event histories; no further analysis or optimization of this NZ assessment.

Reproduction on exact external source/target bytes:
```sh
python -m forecast_v5102.diagnose /tmp/v5100-source-cache results/v5.100/acquisition.json results/v5.101/forecast.json results/v5.101/targets.json /tmp/v5102-diagnostic.json
python -m forecast_v5102.targets /tmp/v5100-source-cache /tmp/v5102-source-cache results/v5.100/acquisition.json results/v5.101/forecast.json results/v5.101/targets.json /tmp/v5102-targets.json
python -m forecast_v5102.run score /tmp/v5102-source-cache results/v5.100/acquisition.json /tmp/v5102-score.json --forecast-ledger results/v5.101/forecast.json --target-ledger results/v5.102/targets.json
```
Compare digests before interpretation; new catalog revisions cannot be silently substituted. No raw files or weights in Git.
