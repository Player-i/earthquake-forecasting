# Forecast v3: the frozen test against strong ETAS

## Result

On the deciding test, 1992-1999, which nothing was fitted or tuned on, v3 beats strong ETAS by **1.20x per M6+
quake** (95% interval 1.15 to 1.26; 703 quakes, 57 subduction zones, 1-hour reporting delay). That clears the
worth-keeping bar (interval above 1) and misses the 5x bar by a wide margin. It also lands on the 1.19x cap that
step 1 measured for anything learnable from the catalog, so the catalog is now essentially used up.

## All test results (pre-registered, M6+ quakes)

Gain per M6+ quake over strong ETAS fed the same quakes with the same delay; 95% intervals from 13-week block
bootstrap. S = strong ETAS plus smaller quakes (M4.0 to completeness) as triggers; S x G = S with the learned
correction; final = S x G blended with basic ETAS and the map (weights 0.74, 0.21, 0.05).

**1992-1999, deciding test (703 quakes)**

| Delay | Final v3 | S x G | S | ETAS over map |
|---|---|---|---|---|
| Instant | 1.20 (1.12 to 1.30) | 1.16 (1.09 to 1.24) | 1.05 (1.00 to 1.10) | 7.0 |
| 10 minutes | 1.18 (1.12 to 1.25) | 1.14 (1.08 to 1.20) | 1.01 (0.98 to 1.05) | 5.9 |
| **1 hour (primary)** | **1.20 (1.15 to 1.26)** | 1.17 (1.12 to 1.22) | 1.00 (0.97 to 1.03) | 4.4 |
| 1 day | 1.29 (1.24 to 1.34) | 1.26 (1.21 to 1.31) | 0.99 (0.96 to 1.02) | 1.8 |

**2020-2026, already seen, for continuity (511 quakes)**

| Delay | Final v3 | S x G | S | ETAS over map |
|---|---|---|---|---|
| Instant | 1.18 (1.08 to 1.28) | 1.18 (1.09 to 1.28) | 1.08 (1.02 to 1.15) | 11.4 |
| 10 minutes | 0.95 (0.61 to 1.19)* | 0.89 (0.50 to 1.19)* | 1.05 (1.00 to 1.11) | 8.1 |
| 1 hour | 1.14 (1.05 to 1.23) | 1.13 (1.06 to 1.22) | 1.04 (0.99 to 1.09) | 5.8 |
| 1 day | 1.17 (1.07 to 1.25) | 1.15 (1.05 to 1.23) | 1.05 (1.01 to 1.08) | 2.4 |

*A Monte Carlo blow-up in one 13-week block, not forecast skill; see Checks. The post-hoc estimate there is 1.12x
(1.05 to 1.19).

M7+ quakes at the 1-hour delay: 1.15x (0.99 to 1.29) on 1992-1999 (65 quakes) and 1.11x (0.89 to 1.35) on
2020-2026 (57 quakes). Too few quakes to separate from 1.

![v3 test results](forecast_v3_test.png)

Figure 1. (a) Gain per M6+ quake over strong ETAS at the primary 1-hour delay as each piece is added, on the
deciding 1992-1999 test and the already-seen 2020-2026 period; the dotted line is step 1's catalog cap. (b) The
final model at each reporting delay; the open diamond is the post-hoc re-estimate of the one result whose
Monte Carlo expected count blew up, and the arrow marks an interval that runs off the scale.

## Where the gain comes from

- **The learned correction does the work.** S x G beats ETAS by 1.17x on the 1990s at 1 hour, and 1.13x on
  2020-2026. The blend adds a little on top (1.20x and 1.14x).
- **Smaller quakes as triggers added nothing on the 1990s** (1.00x), against 1.04x on 2020-2026 and 1.09x in
  development (2010-2019). The 1990s catalog is missing most quakes between M4.0 and completeness, so there is
  little for this upgrade to use.
- **About a quarter of the 1990s gain is level, not pattern** (post-hoc check). Fitted on 2000-2019, ETAS expected
  479 M6+ quakes in 1992-1999 and 703 happened (1.47x more). The correction carries a built-in rate factor
  (about 1.16x) that alone is worth 1.05x on the 1990s and 1.00x on 2020-2026, where ETAS's count was right
  (530 expected, 511 seen). The rest, roughly 1.14x on both periods for the final model, is pattern: M6+ quakes
  landing where and when the correction raised the rate.
- **Longer delays leave more to fix.** At a 1-day delay ETAS misses the first day's aftershocks, and the
  correction recovers part of that rate: 1.29x on the 1990s.

## Checks

- **Rates:** the fast code matches brute-force sums to 3e-15 (2 zones, both test periods, 15 points each, main
  and smaller-quake parents). Block expected counts match the weekly ones to 3e-14, and basic ETAS matches the
  v2 engine to 6e-14.
- **Counts:** 1992-1999 had 11,463 quakes above completeness against 12,929 expected by ETAS (0.89x), but 703
  M6+ against 479 (1.47x). 2020-2026 had 15,258 against 14,876 (1.03x) and 511 M6+ against 530 (0.96x). The 1990s
  catalog is short of small quakes, not of large ones. Every model is scored against ETAS with the same parents,
  so this shifts the level but not who sees what.
- **Targets:** 703 and 511 M6+ quakes in every scorer (checked in code).
- **Monte Carlo error** of the correction's expected count is 0.005 to 0.008 nats per quake (under 1% in gain)
  in every test except 10 minutes on 2020-2026. There, one block (late September to late December 2024) cost
  121 nats because a single control point (2024-10-24) landed right after a small quake, where S's rate is about
  3,000 times ETAS's; controls are drawn from ETAS, so that one point carried 75% of the block's expected count.
  A post-hoc estimate that uses S's exact expected count and the correction's average over the controls gives
  1.12x there and moves every other result by about 0.02 or less (the primary goes from 1.201 to 1.196).
- **Changed after the tests:**
  - At the 1-day delay a few features are constant by construction (1-day windows that the delay empties), and the
    tree library refuses constant inputs, so they were dropped before fitting. A constant carries no information,
    so the model is otherwise as frozen.
  - The post-hoc checks above are labelled as such and replace no pre-registered number.

## What this means

The catalog route has delivered what it can: about 1.2x over strong ETAS, now confirmed on a period nothing
touched. Bigger models, more catalog features and more ensembling will not reach 5x; step 1 measured the cap,
and the test landed on it. Getting further needs information the catalog does not contain, which is what the
research report on other fields takes up.

Files: frozen plan `forecast_v3_preregistration.md`; settings `.cache/forecast_v3/chosen_v3.json`; all numbers in
`.cache/forecast_v3/final/results_all.csv` (pre-registered) and `posthoc.csv` (post hoc).
