# V5.39 · Does a small background rate improve the weekly model?

Freeze the V5.38 floor-only ablation unchanged. It keeps V5.29's
integrated Omori rate and M4 share. Assign no historical reports to
the persistent term. Multiply survival by (1+7q/(35+d))^(-0.1),
where d is observed age in days and q the target fraction. V5.38
suggested this could recover active-week losses without estimating
which events were background. No fit to previous or evaluation labels.

## Selection before scoring

Use [cohort.py](cohort.py) and the V5.23 archive. The day-28 metadata
screen has 127 candidates. Ordered CSV SHA-256 is
2dba67d48ae2552337d293bf2cb10755e8fa06063da0bce77abbf23edb438e07.
Check both clocks and both original files as in V5.38. Require index
strictly before start and verify original counts against the catalog
embedded in each product. Keep the half-open seven days, exact circle
and depth, raw M2.95 and M3.95 reporting boundaries, mainshock exclusions,
28-day maturity and the archived recount. No replacements. Lock manifest
in Git before scoring. No observations during the gap or forecast week.

Reserve windows in order for days 28, 42 and 56. Exclude space-time
intersections with V5.23, V5.31, V5.36, V5.38 and previous reservations
even if subsequently ineligible. Keep only mainshocks in the original
non-embargo V5.23 set. Drop target weeks crossing the December 2025
embargo and issues starting in 2026 with pre-2026 origins. The initial
download screen used target dates. The history restriction is applied
before decoding histories or counting targets. These are different
weeks on familiar sequences. No independent-sequence claim, no pooling.
No training from these panels. Subsequent versions can use aggregate
diagnostics for design and must register their own code before scoring.

## Shared evaluation for the three reserved panels

Weekly maximum category (below M3, M3 to below M4, M4+) including quiet
weeks. Use V5.30 normalization and log scores. Joint gains are exp(mean
paired log difference). Estimate pointwise 95% paired percentile bounds
with 10,000 connected-group resamples, seed 529. Because three attempts
are planned, also require the two-sided 98.3333% interval (Bonferroni
over three primary attempts) to exclude one on the positive side versus
both issued USGS and the incumbent V5.29 before advancing. Require M4
point gain at least one and nonnegative active-week contribution against
both, with at least one M4 hit. The 2.37 goal needs the same adjusted
lower bound at least 2.37 against USGS. Changing sets of cases cannot
establish a gain over a prior version. Always rescore all controls on
the same decisions.

Include active and quiet nats, Brier, M3 and M4 margins, drop-one-group
sensitivity, perfect-information ceiling and per-period diagnostics.
Controls are V5.29 without the floor, full V5.38, V5.36 and the half-
USGS blend. V5.29 stays as a fixed anchor for all three tests. Where
a candidate advances, also compare successors against that incumbent
under the same criteria. Later model selection and subgroup contrasts
remain exploratory. Only pre-cutoff histories calibrate each forecast.
These are offline research scores, with no live product delivery.
