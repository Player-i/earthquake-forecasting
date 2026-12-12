# Forecast v4: head to head against the best

## Result

On 1983-1991, a period no model or analysis had ever been scored on (669 M6+ quakes in 51 zones, 1-hour
reporting delay), **both of our models beat every challenger, with every 95% interval above 1**: the strongest
ETAS versions we could build (including Nandan et al.'s global ETAS and the incompleteness-aware ETAS of the ETH
package), an ensemble of them, and the two published ML models with public code (RECAST and FERN).

The pre-registered verdict for v4 itself is **not met**. v4 beat every outside challenger but lost to our own
earlier model, v3: v4 over v3 was 0.960 (0.931 to 0.992). By the rule set before the test, "v4 surpasses the
best" is false. The strongest model in the test is v3.

| Challenger (1983-1991, 1 hour, M6+) | v4 over it | v3 over it |
|---|---|---|
| Strong ETAS (B) | 1.162 (1.100 to 1.225) | 1.210 (1.147 to 1.279) |
| ETAS plus smaller-quake triggers (S) | 1.154 (1.098 to 1.211) | 1.202 (1.147 to 1.263) |
| ETAS with time-varying completeness | 1.145 (1.078 to 1.212) | 1.192 (1.123 to 1.264) |
| Nandan-style global ETAS | 1.409 (1.329 to 1.492) | 1.468 (1.370 to 1.573) |
| Best ETAS (BE) | 1.265 (1.192 to 1.340) | 1.317 (1.228 to 1.414) |
| ETAS ensemble | 1.156 (1.098 to 1.215) | 1.203 (1.138 to 1.277) |
| RECAST (official code) | 1.131 (1.063 to 1.202) | 1.178 (1.105 to 1.258) |
| FERN+ (official code) | 1.375 (1.275 to 1.478) | 1.432 (1.315 to 1.548) |
| v3 / v4 | 0.960 (0.931 to 0.992) | 1.041 (1.008 to 1.074) |

![Head-to-head results](forecast_v4_test.png)

Figure 1. (a) Gain per M6+ quake of v4 and v3 over each challenger on 1983-1991 at the 1-hour delay, with 95%
block-bootstrap intervals. (b) v4 against v3 on each test period and reporting delay.

## The other test periods

- **1992-1999** (703 M6+): v4 beats every model, including v3 at the instant and 10-minute delays (v4 over v3 at
  1 hour 1.029, 0.995 to 1.066). v3 also beats every outside challenger. v4 over the ETAS ensemble 1.170 (1.131
  to 1.210), over RECAST 1.162 (1.108 to 1.219).
- **2020-2026** (511 M6+, already seen): v4 beats every outside challenger (closest: the ETAS ensemble, 1.088,
  1.019 to 1.154). v3 beats all but the ETAS ensemble (1.059, 0.977 to 1.155). v3 and v4 tie.

## Robustness on 1983-1991

- **Without the Tohoku zone:** every interval of both models over every outside challenger stays above 1 (lowest
  lower bounds: v4 over RECAST 1.052, v3 over RECAST 1.098).
- **Level-matched** (each model rescaled so its expected M6+ total matches the observed total, leaving only where
  and when): v4's gains over outside challengers stay above 1 (lowest lower bound 1.027, over S); v3's stay above
  1.079.
- **M7+** (68 quakes): too few to separate; most intervals include 1.
- Every delay tells the same story: v3 ahead of v4 by 1.5% to 4%, and both ahead of every outside challenger with
  intervals above 1 (lowest lower bound 1.044; RECAST and FERN were scored at the 1-hour delay only).

## Why v4 lost the 1980s

v4 sits on the best ETAS base, which won development (1.19x over strong ETAS on 2010-2019) but did not travel
back in time. Fitted on 2000-2019, it relies on M4 quakes and a single shared kernel tuned to the modern catalog.
In 1983-1991, quakes between M4.0 and completeness are at 0.24x the modern rate, and the best ETAS fell to about
0.92x of plain strong ETAS (1.006x in the 1990s, 1.061x in 2020-2026). v3 sits on plain per-zone strong ETAS and
held up. Lesson: the extra modern-catalog machinery buys skill on modern data and costs robustness.

## Checks

- Every model was scored on the same targets (669, 703 and 511 M6+ quakes), from one shared list.
- Monte Carlo error of any expected count: at most 0.0056 nats per quake.
- The ETAS challengers' rates match brute-force sums to 7e-15 and their expected counts match numerical integrals
  within 0.2% (3 zones, Tohoku included). The harness reproduces earlier development numbers to 1e-15.
- Checksums of every frozen model file were written before any test score (forecast_v4_frozen_hashes.txt), with
  the frozen plan (forecast_v4_preregistration.md).

## Limits

- These are hindcasts on today's revised ComCat catalog, not live forecasts. Only a prospective test settles
  "better in real time".
- The challengers are our implementations. ETAS-STAI mirrors the ETH etas package (it matched the package on one
  zone to the package's tolerance). Nandan-style ETAS and BE are our code for Nandan et al. 2021, which has no
  public code. RECAST and FERN are the official code adapted to our zones; FERN's adaptation (coarser grid,
  subsampled training on 2 CPU cores) may understate it, and it trailed strong ETAS on development too (0.81x).
- v4's correction was switched from M5+ to M5.5+ training targets before the test, on development evidence; this is
  disclosed in the pre-registration.

## What this means

On data none of them saw, our catalog models beat the best ETAS versions and the published ML models by 13% to
47% per M6+ quake. The top model is v3, frozen before this round, and v4's extra machinery did not add robustly.
The claim that would settle it for good is a prospective one: publish frozen forecasts of v3, v4 and the
challengers ahead of time, then score them as quakes come in.

Files: summary tables in `.cache/forecast_v4/final_test/` (`summary_v4_v3.csv`, `summary_no_tohoku_1h.csv`,
`h2h_<period>_<delay>.csv`).
