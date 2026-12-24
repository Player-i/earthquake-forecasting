# V5.80 — Independent Italian static-forecast transfer (completed, negative)

Frozen protocol/code: commit `fa8ca967428d15c2340f0021544cec306f864c0b`. All three immutable source files passed byte-length, Git blob and SHA-256 checks. The 8,993-cell forecast and canonical mask agreed exactly, all catalog rows matched the prespecified reporting cell and all observed space–magnitude bins had positive HZA_TI rates. Post-freeze synthetic tests: **4 passed** (`python -m forecast_v580.test_run`). Raw source artifacts remained in an external temporary cache.

The 24 targets over the original UTC 2010–2020 horizon exceeded the archived expected count of 18.20888767. Applying the unchanged factor 0.95 reduced expected count to 17.29844329 and worsened integrated likelihood.

| Metric | Archived HZA_TI (identity) | Fixed factor 0.95 |
|---|---:|---:|
| Ten-year expected count | 18.20888767 | 17.29844329 |
| Ten-year count log likelihood (nats) | −3.34778167 | −3.66837635 |
| Joint annual-bin integrated log likelihood (nats) | −259.65983902 | −259.98043370 |

Joint and count paired difference: **−0.32059468 nats**, geometric gain **0.98673071× per earthquake** (1.33% lower likelihood), and **0.96844899× per calendar year**. Conditional spatial/magnitude gain is 0 by construction. Geographic paired 95% percentile interval (34 fixed blocks): [0.96832311, 1.37951657] per report (125 zero-report draws); secondary paired temporal interval over five two-year blocks: [0.96711154, 2.36115543] per report (96 zero-report draws), [0.84319978, 1.08971382] per year. Both intervals include 1. Leave-one-two-year-block-out gain: [0.97927268,1.02177597]. The prespecified early and late half-horizon gains were 0.98139777× and 0.99424555× respectively. Active-year delta −0.77581687 nats; quiet-year delta +0.45522219 nats. Both promising and diagnostic 1.30 gates fail.

**Interpretation.** The fixed downward rate correction does not transfer to this source's already-underpredicting total. The archive itself is independent geography and accepts pre-issued static forecasts; the scalar was selected elsewhere and no new fitting or target-dependent information was used. The archive is reproducibility-pinned, not witnessed original release-byte authentication. This is one ten-year prospective research forecast scored retrospectively—not an issued agency short-term/aftershock forecast or a learned-ensemble evaluation. Calendar years and geographic blocks are not independent re-issued forecasts; sparse clustered large earthquakes yield wide descriptive intervals. No SOTA claim, promotion or tuning on this panel.

Future work: test a genuinely independent archived short-horizon release or pre-register a new untouched source with baseline-specific information allowed before issuance. Do not retune the scalar on these targets.

An independent offline implementation using Decimal grid sums, direct
spatial/magnitude interval membership (not lattice rounding), and
resampling block sufficient statistics reproduced the raw input hashes,
all counts and integrated likelihood contrasts, both paired confidence
intervals, and active/quiet contributions:

```bash
python -m forecast_v580.verify /external/cache results/v5.80/result.json
```

A separate reviewer also verified the integrated log-gain and count/joint
score decomposition from the aggregate ledger. No target-informed
candidate or comparator was chosen after the protocol freeze.
