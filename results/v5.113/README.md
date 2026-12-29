# V5.113 — parallel research checkpoint, synthetic-only results

**No new empirical operational result.** PR #11 parent 882f5cb85cadeeb726347c259bdcc4f1ec431529 (V5.112); prior V5.102 reported 1.01145173× versus SUP for five reports (95% interval 0.7262–1.2828). The operational 1.30× target remains unmet. V5.111 remains blocked on authorized original-issue metadata with complete prior reservations and independent physical overlap clearance; V5.109’s blocked restore was not retried. Earlier ledgers preserved.

## Synthetic fixed-issuance adapter

Protocol frozen at 990c5650cbc89b42ca87e13969669d587db189c2; scoring code frozen at 772c610ab8e30709d789b8290271f4814f5cc333 before first score. Same 6 arbitrary arm count vectors and cells for candidate and equal baseline, strictly earlier verified label releases, fixed weights across each issue, integrated Poisson likelihood including quiet cells. 32 synthetic calibration issues and 64 independently generated assessment issues per scenario. Unchanged design, all four scenarios retained.

| Invented scenario | Reports | Candidate / equal, paired 95% interval | Count-matched / equal | Candidate / strongest observed single arm (descriptive) |
|---|---:|---:|---:|---:|
| Stationary | 259 | 1.16435 [1.11837, 1.20719] | 1.14043 | 0.82268 |
| Mid-assessment change | 365 | 1.22026 [1.12191, 1.31582] | 1.19190 | 1.23361 |
| Alternating | 377 | 1.00596 [0.98519, 1.03112] | 1.02124 | 1.02753 |
| Equal-mixture truth | 351 | 0.99683 [0.98546, 1.00672] | 0.99819 | 1.33886 |

The candidate does poorly relative to the stationary true individual model and has no conclusive primary gain under rapid alternation or equal-mixture truth. The observed strongest individual is not a prechosen confirmatory comparator. Per-report multiplier exp(sum paired integrated nats / total assessed reports), paired 2,000 eight-issue block bootstrap as frozen. All detailed aggregate contrasts and intervals: synthetic_issuance.json. Independent recomputation confirmed cell-Poisson vs total+multinomial within 7.11e-15 nats; fresh implementation reproduced entire aggregate set within 1.71e-13. Output exactly reproduced by separate runner, including after three engineering fixes, SHA256 fb9cbbcc63ad989a7c8d76522dea9a4485cc481b17ee968bf4c3f130c5ff97e6.

These are **not** the learned ensemble's predictions or real earthquake outcomes. The actual learned bank/weights and original issue inputs are not available; the synthetic result is not evidence of progress toward 1.30× against actual USGS forecasts.

## Other research tracks

- Geometry: determinant-preserving locally inferred elliptical triggering, integration on Cartesian km rectangles, mask-mass-matched isotropic and rotated controls. Fresh review found duplicate source inflation of triggering and directional confidence; added explicit canonical-ID guard and regressions. 12 tests, plus 40 invented subdivision stress cases max absolute residual 2.89e-16.
- Completeness: single-parent observation-thinned Gamma–Poisson model with exact delay-integrated history and target exposure, common reporting population, detection/delay/complete-history ablations, separate physical diagnostics. 12 tests. Real law and prior require independent calibration. Do not multiply the full spatial intensity by the count model; V5.114 tests a coherent shared count plus conditional spatial allocation.
- USGS original release provenance: current metadata floor checked 47 existing ledgers, 2,833 rows, 41 matching source-embedded prior pins, six unpinned files, 454 identifier strings (318 from pinned files, not distinct earthquakes). V5.25 reservation unavailable, one hash-only ledger, physical overlap and complete reservations unproved. V5.112's 93 potential current-origin proxy associations are not 93 authenticated historical releases. New necessary-only release gate requires chronology, public receipt, exact version, and supersession proof; cannot independently authenticate those claims. No new actual labels or products retrieved.
- International: JMA dated WARP archive discovery, potentially useful GeoNet original release candidates, INGV archive restricted. Exact original versions, native operational target semantics and matched independent panels are still required; binary exceedance forecasts cannot be scored as point-process rates. See international.md for public source references and gates.

## Verification and reproduction

Component code/review commit 23368d62c547561ba27afcd29fbeaf09779d5c0b; post-score fail-closed fix commit ad4536b8c9e96a755d032095eaef8baaaa53ac64 verified byte-identical aggregate output (unsigned count overflow, arithmetic overflow, contradictory release timestamps). No change to predeclared protocol or scores. 45 new V5.113 tests, 136 total including V5.104–V5.113, all pass locally:

```
python -m unittest $(find forecast_v510{4,5,6,7,8,9} forecast_v511{0,1,2,3} -maxdepth 1 -name 'test*.py'|sort|sed 's#/#.#;s#\.py$##') -q
python -m forecast_v5113.synthetic_issuance /tmp/v5113-synthetic.json
```

No raw catalogs, private weights, cached observations, or event-level outputs committed. No deployment, warning, schedule, merge or main modification. Next step: factorial joint geometry/completeness distribution synthetic stress test, followed by authenticated original issue-time independent assessment only if preregistered data and reservation gates can be met.

Independent archive audit: [Library of Congress USGS Earthquake Hazards Program capture](https://webarchive-beta.loc.gov/playback-services/general/20240224010919mp_/https%3A/www.usgs.gov/programs/earthquake-hazards) establishes a dated site capture, not an exact original OAF forecast. [LOC collection search](https://www.loc.gov/programs/web-archiving/for-researchers/searching-the-web-archive/), [JMA WARP exact-resource capture calendars](https://warp.ndl.go.jp/en/info/help), and [NZ National Library web archive](https://webarchive.natlib.govt.nz/help) are metadata-only next routes; NZ's limited pilot corpus cannot establish absence of a GeoNet capture. [USGS ENS product help](https://earthquake.usgs.gov/ens/help_product) describes early notifications, insufficient for mature ≥60-day release provenance. No exact historical forecast capture was demonstrated. Do not shift an elapsed official forecast window to make it eligible.
